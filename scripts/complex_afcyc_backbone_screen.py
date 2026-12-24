#!/usr/bin/env python3
"""RFpeptides-style complex AfCycDesign screen for cyclic binder sequences.

For each sequence, this script predicts a target-binder complex with
ColabDesign binder mode, saves the predicted PDB, then computes the
target-aligned binder C-alpha RMSD against the RFdiffusion design model.

Expected reference layout for the current RFpeptides pilot:
  - reference target chain: B
  - reference cyclic binder chain: A

ColabDesign binder-mode output often writes target as chain A and binder as
chain B.  This script detects the mobile chains by C-alpha counts before
computing RMSD, so the final metric is not tied to that output convention.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

import jax
import jax.tree_util as _jtu

for _name in ("tree_map", "tree_flatten", "tree_unflatten", "tree_leaves"):
    if not hasattr(jax, _name):
        setattr(jax, _name, getattr(_jtu, _name))

from colabdesign import mk_af_model  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone-pdb", type=Path, default=None)
    ap.add_argument(
        "--backbone-pdb-col",
        default="",
        help="Optional CSV column containing per-row reference complex PDB paths.",
    )
    ap.add_argument("--sequences-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--entry-col", default="entry_id")
    ap.add_argument("--sequence-col", default="sequence")
    ap.add_argument("--source-col", default="source")
    ap.add_argument("--ref-target-chain", default="B")
    ap.add_argument("--ref-binder-chain", default="A")
    ap.add_argument("--num-recycles", type=int, default=1)
    ap.add_argument("--models", default="", help="Optional comma-separated model ids, e.g. 0,1")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--use-binder-template", action="store_true")
    ap.add_argument("--no-cyclic", action="store_true")
    ap.add_argument(
        "--explicit-cyclic-offset",
        action="store_true",
        help=(
            "Inject an explicit cyclic residue-index offset for the binder chain "
            "after ColabDesign prep_inputs(). This makes binder first/last residues "
            "adjacent in AF relative positional features."
        ),
    )
    ap.add_argument(
        "--preserve-target-chain-ids",
        action="store_true",
        help=(
            "Represent comma-separated target chains as distinct AlphaFold multimer "
            "chains instead of the two-chain target/binder grouping used by "
            "ColabDesign binder mode."
        ),
    )
    ap.add_argument("--max-sequences", type=int, default=0)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed rows from an existing partial/final CSV in --out-dir.",
    )
    return ap.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields or ["entry_id"])
        writer.writeheader()
        writer.writerows(rows)


def chain_ca_counts(pdb: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    seen: set[tuple[str, str, str]] = set()
    for line in pdb.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        chain = line[21:22].strip() or "_"
        key = (chain, line[22:26], line[26:27])
        if key in seen:
            continue
        seen.add(key)
        counts[chain] = counts.get(chain, 0) + 1
    return counts


def detect_mobile_chains(
    ref_pdb: Path,
    mobile_pdb: Path,
    ref_target_chain: str,
    ref_binder_chain: str,
) -> tuple[str, str]:
    ref_counts = chain_ca_counts(ref_pdb)
    mobile_counts = chain_ca_counts(mobile_pdb)
    target_chains = [c.strip() for c in ref_target_chain.split(",") if c.strip()]
    target_lengths = {chain: ref_counts[chain] for chain in target_chains}
    binder_len = ref_counts[ref_binder_chain]

    # Prefer the original chain labels. This is essential for multichain targets
    # such as the IL-17A dimer, where no individual mobile chain has the summed
    # length of the complete receptor assembly.
    if (
        all(mobile_counts.get(chain) == target_lengths[chain] for chain in target_chains)
        and mobile_counts.get(ref_binder_chain) == binder_len
    ):
        return ",".join(target_chains), ref_binder_chain

    # ColabDesign binder mode may concatenate a multichain target into one
    # output chain while retaining the binder as the other chain. The reference
    # still carries the biological assembly as separate chains, but its CA order
    # matches the concatenated mobile target and can be aligned directly.
    summed_target_length = sum(target_lengths.values())
    combined_targets = sorted(
        chain for chain, count in mobile_counts.items() if count == summed_target_length
    )
    combined_binders = sorted(
        chain
        for chain, count in mobile_counts.items()
        if count == binder_len and chain not in combined_targets
    )
    if combined_targets and combined_binders:
        return combined_targets[0], combined_binders[0]

    unused = set(mobile_counts)
    matched_targets: list[str] = []
    for ref_chain in target_chains:
        length = target_lengths[ref_chain]
        candidates = sorted(chain for chain in unused if mobile_counts[chain] == length)
        if not candidates:
            raise ValueError(
                f"Cannot match reference target chain {ref_chain} length={length}; "
                f"ref={ref_counts}, mobile={mobile_counts}"
            )
        chosen = candidates[0]
        matched_targets.append(chosen)
        unused.remove(chosen)
    binder_candidates = sorted(chain for chain in unused if mobile_counts[chain] == binder_len)
    if not binder_candidates:
        raise ValueError(
            f"Cannot detect mobile chains by length. ref={ref_counts}, mobile={mobile_counts}"
        )
    return ",".join(matched_targets), binder_candidates[0]


def run_complex_rmsd(
    ref_pdb: Path,
    mobile_pdb: Path,
    ref_target_chain: str,
    ref_binder_chain: str,
) -> dict[str, Any]:
    mobile_target_chain, mobile_binder_chain = detect_mobile_chains(
        ref_pdb=ref_pdb,
        mobile_pdb=mobile_pdb,
        ref_target_chain=ref_target_chain,
        ref_binder_chain=ref_binder_chain,
    )
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "complex_aligned_binder_rmsd.py"),
        "--ref-pdb",
        str(ref_pdb),
        "--mobile-pdb",
        str(mobile_pdb),
        "--ref-target-chain",
        ref_target_chain,
        "--mobile-target-chain",
        mobile_target_chain,
        "--ref-binder-chain",
        ref_binder_chain,
        "--mobile-binder-chain",
        mobile_binder_chain,
        "--cyclic-permute-binder",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=True)
    out: dict[str, Any] = {
        "mobile_target_chain": mobile_target_chain,
        "mobile_binder_chain": mobile_binder_chain,
    }
    for token in result.stdout.replace("\n", " ").split():
        if token.startswith("target_RMSD="):
            out["target_RMSD_A"] = float(token.split("=", 1)[1])
        elif token.startswith("binder_CA_RMSD="):
            out["target_aligned_binder_RMSD_A"] = float(token.split("=", 1)[1])
        elif token.startswith("cyclic_shift="):
            out["cyclic_shift"] = int(token.split("=", 1)[1])
    return out


def extract_metrics(af_model) -> dict[str, Any]:
    aux = af_model.aux
    binder_len = int(getattr(af_model, "_binder_len", 0) or 0)
    plddt_arr = np.asarray(aux.get("plddt", []), dtype=float).reshape(-1)
    binder_plddt = math.nan
    if binder_len > 0 and plddt_arr.size >= binder_len:
        binder_plddt = float(np.mean(plddt_arr[-binder_len:]) * 100.0)

    ipae = math.nan
    log = aux.get("log", {})
    if "i_pae" in log:
        ipae = float(log["i_pae"]) * 31.0

    model_rmsd = math.nan
    losses = aux.get("losses", {})
    if "rmsd" in losses:
        model_rmsd = float(losses["rmsd"])

    return {
        "binder_plddt_100": binder_plddt,
        "iPAE_A": ipae,
        "model_RMSD_A": model_rmsd,
        "ptm": float(aux.get("ptm", math.nan)),
        "i_ptm": float(aux.get("i_ptm", math.nan)),
    }


def preserve_target_chain_ids(
    af_model,
    ref_pdb: Path,
    ref_target_chain: str,
    ref_binder_chain: str,
) -> dict[str, Any]:
    """Restore biological target-chain boundaries in multimer input features."""
    target_chains = [c.strip() for c in ref_target_chain.split(",") if c.strip()]
    if len(target_chains) <= 1:
        return {
            "target_chain_ids_preserved": False,
            "af_chain_lengths": ",".join(str(x) for x in af_model._lengths),
        }

    counts = chain_ca_counts(ref_pdb)
    chain_lengths = [counts[c] for c in target_chains] + [counts[ref_binder_chain]]
    if sum(chain_lengths) != int(af_model._inputs["residue_index"].shape[0]):
        raise ValueError(
            "Cannot preserve target chain ids because reference and AlphaFold "
            f"lengths differ: reference={chain_lengths}, "
            f"af={af_model._inputs['residue_index'].shape[0]}"
        )

    chain_index = np.concatenate(
        [np.full(length, index, dtype=np.int32) for index, length in enumerate(chain_lengths)]
    )
    af_model._inputs["asym_id"] = chain_index
    af_model._inputs["sym_id"] = chain_index
    af_model._inputs["entity_id"] = chain_index
    af_model._lengths = chain_lengths
    return {
        "target_chain_ids_preserved": True,
        "af_chain_lengths": ",".join(str(x) for x in chain_lengths),
    }


def apply_explicit_cyclic_offset(af_model) -> dict[str, Any]:
    """Patch AlphaFold relative-position offsets for a head-to-tail cyclic binder.

    ColabDesign's binder-mode `cyclic=True` is not guaranteed to add an explicit
    `batch["offset"]` feature in all installed versions. AlphaFold multimer uses
    `batch["offset"]` when present; otherwise it falls back to linear
    `residue_index` differences. This patch keeps target and inter-chain offsets
    unchanged, but replaces binder-vs-binder offsets with the shortest signed
    cyclic sequence separation.
    """
    if not hasattr(af_model, "_inputs"):
        raise ValueError("AfCycDesign model has no _inputs; call prep_inputs first")
    target_len = int(getattr(af_model, "_target_len", 0) or 0)
    binder_len = int(getattr(af_model, "_binder_len", 0) or 0)
    total_len = target_len + binder_len
    if target_len <= 0 or binder_len <= 1:
        raise ValueError(f"Invalid target/binder lengths: target={target_len}, binder={binder_len}")

    residue_index = np.asarray(af_model._inputs["residue_index"], dtype=np.int32)
    if residue_index.shape[0] != total_len:
        raise ValueError(
            f"Unexpected residue_index length {residue_index.shape[0]} != target+binder {total_len}"
        )

    offset = residue_index[:, None] - residue_index[None, :]
    local = np.arange(binder_len, dtype=np.int32)
    cyclic = local[:, None] - local[None, :]
    half = binder_len / 2.0
    cyclic = np.where(cyclic > half, cyclic - binder_len, cyclic)
    cyclic = np.where(cyclic < -half, cyclic + binder_len, cyclic)

    b0 = target_len
    offset[b0 : b0 + binder_len, b0 : b0 + binder_len] = cyclic
    af_model._inputs.setdefault("batch", {})["offset"] = offset.astype(np.int32)
    return {
        "cyclic_offset_applied": True,
        "cyclic_offset_target_len": target_len,
        "cyclic_offset_binder_len": binder_len,
        "cyclic_offset_first_last": int(offset[b0, b0 + binder_len - 1]),
        "cyclic_offset_last_first": int(offset[b0 + binder_len - 1, b0]),
    }


def fmt(value: Any, digits: int = 3) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(v) or math.isinf(v):
        return ""
    return f"{v:.{digits}f}"


def main() -> int:
    args = parse_args()
    rows = read_csv(args.sequences_csv)
    if args.max_sequences > 0:
        rows = rows[: args.max_sequences]
    if args.backbone_pdb is None and not args.backbone_pdb_col:
        raise SystemExit("Either --backbone-pdb or --backbone-pdb-col is required")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_ids = [int(x) for x in args.models.split(",") if x.strip()] or None
    num_models = len(model_ids) if model_ids is not None else None
    af_model = mk_af_model(
        protocol="binder",
        data_dir=args.data_dir,
        use_multimer=True,
        initial_guess=True,
    )

    results: list[dict[str, Any]] = []
    completed_entries: set[str] = set()
    if args.resume:
        final_csv = args.out_dir / "complex_afcyc_results.csv"
        partial_csv = args.out_dir / "complex_afcyc_results_partial.csv"
        resume_csv = final_csv if final_csv.exists() else partial_csv
        if resume_csv.exists():
            results = read_csv(resume_csv)
            completed_entries = {
                row.get(args.entry_col, "").strip()
                for row in results
                if row.get(args.entry_col, "").strip()
            }
            print(
                f"[resume] loaded {len(results)} rows from {resume_csv}; "
                f"completed entries={len(completed_entries)}",
                flush=True,
            )
    for i, row in enumerate(rows, 1):
        entry_id = row.get(args.entry_col, f"seq{i}").strip() or f"seq{i}"
        if entry_id in completed_entries:
            print(f"[{i}/{len(rows)}] {entry_id}: already complete, skipping", flush=True)
            continue
        sequence = row.get(args.sequence_col, "").strip().upper()
        if not sequence:
            continue
        backbone_pdb = args.backbone_pdb
        if args.backbone_pdb_col:
            backbone_pdb = Path(row.get(args.backbone_pdb_col, "")).expanduser()
        if backbone_pdb is None or not backbone_pdb.exists():
            print(f"[{i}/{len(rows)}] {entry_id}: missing backbone PDB {backbone_pdb}", flush=True)
            continue
        source = row.get(args.source_col, "")
        print(f"[{i}/{len(rows)}] {entry_id} {source} {sequence}", flush=True)

        pred_pdb = args.out_dir / "pdbs" / f"{entry_id}_complex_afcyc.pdb"
        pred_pdb.parent.mkdir(parents=True, exist_ok=True)
        status = "ok"
        metrics: dict[str, Any] = {}
        rmsd_metrics: dict[str, Any] = {}
        try:
            af_model.prep_inputs(
                pdb_filename=str(backbone_pdb),
                target_chain=args.ref_target_chain,
                binder_chain=args.ref_binder_chain,
                use_binder_template=bool(args.use_binder_template),
                cyclic=not args.no_cyclic,
            )
            chain_metrics: dict[str, Any] = {
                "target_chain_ids_preserved": False,
                "af_chain_lengths": ",".join(str(x) for x in af_model._lengths),
            }
            if args.preserve_target_chain_ids:
                chain_metrics = preserve_target_chain_ids(
                    af_model,
                    ref_pdb=backbone_pdb,
                    ref_target_chain=args.ref_target_chain,
                    ref_binder_chain=args.ref_binder_chain,
                )
            offset_metrics: dict[str, Any] = {"cyclic_offset_applied": False}
            if args.explicit_cyclic_offset and not args.no_cyclic:
                offset_metrics = apply_explicit_cyclic_offset(af_model)
            predict_kwargs: dict[str, Any] = {
                "seq": sequence,
                "num_recycles": int(args.num_recycles),
            }
            if model_ids is not None:
                predict_kwargs["models"] = model_ids
                predict_kwargs["num_models"] = num_models
            af_model.predict(**predict_kwargs)
            metrics = extract_metrics(af_model)
            metrics.update(chain_metrics)
            metrics.update(offset_metrics)
            af_model.save_pdb(str(pred_pdb))
            rmsd_metrics = run_complex_rmsd(
                ref_pdb=backbone_pdb,
                mobile_pdb=pred_pdb,
                ref_target_chain=args.ref_target_chain,
                ref_binder_chain=args.ref_binder_chain,
            )
            print(
                "  pLDDT={plddt} iPAE={ipae} binder_RMSD={rmsd}".format(
                    plddt=fmt(metrics.get("binder_plddt_100"), 2),
                    ipae=fmt(metrics.get("iPAE_A"), 2),
                    rmsd=fmt(rmsd_metrics.get("target_aligned_binder_RMSD_A"), 3),
                ),
                flush=True,
            )
        except Exception as exc:
            status = f"failed:{exc.__class__.__name__}"
            print(f"  [warn] {status}: {exc}", flush=True)

        out_row: dict[str, Any] = dict(row)
        out_row.update(
            {
                "entry_id": entry_id,
                "source": source,
                "sequence": sequence,
                "backbone_pdb": str(backbone_pdb),
                "pred_pdb": str(pred_pdb) if pred_pdb.exists() else "",
                "num_recycles": str(args.num_recycles),
                "models": args.models,
                "status": status,
                "target_chain_ids_preserved": metrics.get(
                    "target_chain_ids_preserved", False
                ),
                "af_chain_lengths": metrics.get("af_chain_lengths", ""),
                "binder_plddt_100": fmt(metrics.get("binder_plddt_100"), 2),
                "iPAE_A": fmt(metrics.get("iPAE_A"), 2),
                "model_RMSD_A": fmt(metrics.get("model_RMSD_A"), 2),
                "ptm": fmt(metrics.get("ptm"), 3),
                "i_ptm": fmt(metrics.get("i_ptm"), 3),
                "target_RMSD_A": fmt(rmsd_metrics.get("target_RMSD_A"), 3),
                "target_aligned_binder_RMSD_A": fmt(
                    rmsd_metrics.get("target_aligned_binder_RMSD_A"), 3
                ),
                "cyclic_shift": str(rmsd_metrics.get("cyclic_shift", "")),
                "mobile_target_chain": rmsd_metrics.get("mobile_target_chain", ""),
                "mobile_binder_chain": rmsd_metrics.get("mobile_binder_chain", ""),
            }
        )
        results.append(out_row)
        write_csv(args.out_dir / "complex_afcyc_results_partial.csv", results)

    write_csv(args.out_dir / "complex_afcyc_results.csv", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

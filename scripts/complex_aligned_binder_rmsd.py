#!/usr/bin/env python3
"""Target-aligned peptide C-alpha RMSD for cyclic binder complexes.

This follows the RFpeptides binder evaluation geometry: superpose complexes by
the target chain, then measure the designed peptide/binder chain RMSD in that
target-aligned frame.  It is intentionally independent of AlphaFold internals so
it can compare design models, AfCycDesign predictions, or crystal complexes.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-pdb", type=Path, required=True)
    ap.add_argument("--mobile-pdb", type=Path, required=True)
    ap.add_argument("--ref-target-chain", required=True)
    ap.add_argument("--mobile-target-chain", required=True)
    ap.add_argument("--ref-binder-chain", required=True)
    ap.add_argument("--mobile-binder-chain", required=True)
    ap.add_argument("--cyclic-permute-binder", action="store_true")
    ap.add_argument("--out-csv", type=Path, default=None)
    return ap.parse_args()


def ca_coords_by_residue(pdb: Path, chain: str) -> list[tuple[str, np.ndarray]]:
    coords: list[tuple[str, np.ndarray]] = []
    seen: set[tuple[str, str, str]] = set()
    chains = [c.strip() for c in chain.split(",") if c.strip()]
    for line in pdb.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[21:22] not in chains:
            continue
        if line[12:16].strip() != "CA":
            continue
        key = (line[21:22], line[22:26], line[26:27])
        if key in seen:
            continue
        seen.add(key)
        coords.append(
            (
                f"{line[22:26].strip()}{line[26:27].strip()}",
                np.array(
                    [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ],
                    dtype=float,
                ),
            )
        )
    if not coords:
        raise ValueError(f"No CA atoms found in {pdb} chain {chain!r}")
    return coords


def kabsch(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return rotation and translation mapping mobile coordinates onto ref."""
    if mobile.shape != ref.shape:
        raise ValueError(f"shape mismatch: mobile {mobile.shape}, ref {ref.shape}")
    mob_centroid = mobile.mean(axis=0)
    ref_centroid = ref.mean(axis=0)
    mob0 = mobile - mob_centroid
    ref0 = ref - ref_centroid
    h = mob0.T @ ref0
    u, _s, vt = np.linalg.svd(h)
    # Coordinates are represented as row vectors and transformed as X @ R + t.
    # For H = X^T Y, the optimal row-vector rotation is U @ Vt.
    r = u @ vt
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = u @ vt
    t = ref_centroid - mob_centroid @ r
    return r, t


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def best_cyclic_binder_rmsd(ref: np.ndarray, mobile: np.ndarray) -> tuple[float, int]:
    if len(ref) != len(mobile):
        raise ValueError(f"binder length mismatch: {len(ref)} vs {len(mobile)}")
    best = (math.inf, 0)
    for shift in range(len(mobile)):
        shifted = np.roll(mobile, -shift, axis=0)
        value = rmsd(shifted, ref)
        if value < best[0]:
            best = (value, shift)
    return best


def main() -> int:
    args = parse_args()

    ref_target = np.array([c for _rid, c in ca_coords_by_residue(args.ref_pdb, args.ref_target_chain)])
    mobile_target = np.array([c for _rid, c in ca_coords_by_residue(args.mobile_pdb, args.mobile_target_chain)])
    n_target = min(len(ref_target), len(mobile_target))
    if n_target < 3:
        raise ValueError("Need at least 3 target CA atoms for alignment")
    if len(ref_target) != len(mobile_target):
        ref_target = ref_target[:n_target]
        mobile_target = mobile_target[:n_target]

    rot, trans = kabsch(mobile_target, ref_target)
    mobile_target_aligned = mobile_target @ rot + trans
    target_rmsd = rmsd(mobile_target_aligned, ref_target)

    ref_binder = np.array([c for _rid, c in ca_coords_by_residue(args.ref_pdb, args.ref_binder_chain)])
    mobile_binder = np.array([c for _rid, c in ca_coords_by_residue(args.mobile_pdb, args.mobile_binder_chain)])
    mobile_binder_aligned = mobile_binder @ rot + trans

    if args.cyclic_permute_binder:
        binder_rmsd, cyclic_shift = best_cyclic_binder_rmsd(ref_binder, mobile_binder_aligned)
    else:
        binder_rmsd = rmsd(mobile_binder_aligned, ref_binder)
        cyclic_shift = 0

    row = {
        "ref_pdb": str(args.ref_pdb),
        "mobile_pdb": str(args.mobile_pdb),
        "ref_target_chain": args.ref_target_chain,
        "mobile_target_chain": args.mobile_target_chain,
        "ref_binder_chain": args.ref_binder_chain,
        "mobile_binder_chain": args.mobile_binder_chain,
        "target_ca_count": str(n_target),
        "binder_ca_count": str(len(ref_binder)),
        "target_aligned_target_rmsd": f"{target_rmsd:.6f}",
        "target_aligned_binder_ca_rmsd": f"{binder_rmsd:.6f}",
        "cyclic_shift": str(cyclic_shift),
    }
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    print(
        f"target_RMSD={target_rmsd:.3f} A "
        f"binder_CA_RMSD={binder_rmsd:.3f} A cyclic_shift={cyclic_shift}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

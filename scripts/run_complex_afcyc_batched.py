#!/usr/bin/env python3
"""Run complex AfCyc screening in restartable chunks and merge exact results."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["entry_id"])
        writer.writeheader()
        writer.writerows(materialized)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--backbone-pdb-col", default="backbone_pdb")
    parser.add_argument("--entry-col", default="entry_id")
    parser.add_argument("--sequence-col", default="sequence")
    parser.add_argument("--source-col", default="source")
    parser.add_argument("--ref-target-chain", default="A")
    parser.add_argument("--ref-binder-chain", default="B")
    parser.add_argument("--num-recycles", type=int, required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--explicit-cyclic-offset", action="store_true")
    parser.add_argument("--preserve-target-chain-ids", action="store_true")
    args = parser.parse_args()

    source_path = args.sequences_csv.resolve()
    out_dir = args.out_dir.resolve()
    expected = read_rows(source_path)
    if not expected:
        raise ValueError(f"empty AfCyc input: {source_path}")
    expected_ids = [row[args.entry_col] for row in expected]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("AfCyc input entry ids are not unique")

    batch_root = out_dir / "batches"
    for start in range(0, len(expected), args.chunk_size):
        index = start // args.chunk_size + 1
        batch_dir = batch_root / f"batch_{index:04d}"
        input_path = batch_root / f"batch_{index:04d}_input.csv"
        result_path = batch_dir / "complex_afcyc_results.csv"
        write_rows(input_path, expected[start : start + args.chunk_size])
        if result_path.exists() and result_path.stat().st_size > 0:
            print(f"[afcyc-batch-reuse] {index}", flush=True)
            continue
        batch_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(ROOT / "scripts/complex_afcyc_backbone_screen.py"),
            "--sequences-csv", str(input_path),
            "--out-dir", str(batch_dir),
            "--backbone-pdb-col", args.backbone_pdb_col,
            "--entry-col", args.entry_col,
            "--sequence-col", args.sequence_col,
            "--source-col", args.source_col,
            "--ref-target-chain", args.ref_target_chain,
            "--ref-binder-chain", args.ref_binder_chain,
            "--num-recycles", str(args.num_recycles),
            "--models", args.models,
            "--data-dir", str(args.data_dir.resolve()),
        ]
        if args.explicit_cyclic_offset:
            command.append("--explicit-cyclic-offset")
        if args.preserve_target_chain_ids:
            command.append("--preserve-target-chain-ids")
        with (batch_dir / "complex_afcyc.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"[afcyc-batch-complete] {index}", flush=True)

    merged: list[dict[str, str]] = []
    batch_count = (len(expected) + args.chunk_size - 1) // args.chunk_size
    for index in range(1, batch_count + 1):
        merged.extend(read_rows(batch_root / f"batch_{index:04d}/complex_afcyc_results.csv"))
    observed_ids = [row[args.entry_col] for row in merged]
    if observed_ids != expected_ids:
        raise ValueError(
            f"AfCyc merge order/content mismatch: expected={len(expected_ids)} observed={len(observed_ids)}"
        )
    write_rows(out_dir / "complex_afcyc_results.csv", merged)
    print(f"[afcyc-batch-merged] rows={len(merged)} batches={batch_count}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

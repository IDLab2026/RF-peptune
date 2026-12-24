#!/usr/bin/env python3
"""Apply configurable absolute and paired gates to an action-screen batch."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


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


def finite(row: Mapping[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--afcyc-csv", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--min-plddt", type=float, required=True)
    parser.add_argument("--max-ipae", type=float, required=True)
    parser.add_argument("--max-rmsd", type=float, required=True)
    parser.add_argument("--min-delta-plddt", type=float, required=True)
    parser.add_argument("--max-delta-ipae", type=float, required=True)
    parser.add_argument("--max-delta-rmsd", type=float, required=True)
    args = parser.parse_args()

    rows = read_rows(args.afcyc_csv.resolve())
    parents = {
        row["seed_entry_id"]: row
        for row in rows
        if row.get("pair_role") == "parent"
    }
    if not parents:
        raise ValueError("no pair_role=parent rows")
    output: list[dict[str, Any]] = []
    for row in rows:
        if row.get("pair_role") != "candidate":
            continue
        parent = parents.get(row["seed_entry_id"])
        if parent is None:
            raise KeyError(f"missing parent for {row['entry_id']}")
        values = {
            "plddt": finite(row, "binder_plddt_100"),
            "ipae": finite(row, "iPAE_A"),
            "rmsd": finite(row, "target_aligned_binder_RMSD_A"),
            "parent_plddt": finite(parent, "binder_plddt_100"),
            "parent_ipae": finite(parent, "iPAE_A"),
            "parent_rmsd": finite(parent, "target_aligned_binder_RMSD_A"),
        }
        valid = row.get("status", "ok") == "ok" and all(
            value is not None for value in values.values()
        )
        if valid:
            delta_plddt = float(values["plddt"]) - float(values["parent_plddt"])
            delta_ipae = float(values["ipae"]) - float(values["parent_ipae"])
            delta_rmsd = float(values["rmsd"]) - float(values["parent_rmsd"])
            absolute = (
                float(values["plddt"]) >= args.min_plddt
                and float(values["ipae"]) <= args.max_ipae
                and float(values["rmsd"]) <= args.max_rmsd
            )
            paired = (
                delta_plddt >= args.min_delta_plddt
                and delta_ipae <= args.max_delta_ipae
                and delta_rmsd <= args.max_delta_rmsd
            )
        else:
            delta_plddt = delta_ipae = delta_rmsd = math.nan
            absolute = paired = False
        output.append({
            **row,
            "parent_screen_plddt": values["parent_plddt"] if valid else "",
            "parent_screen_ipae_A": values["parent_ipae"] if valid else "",
            "parent_screen_rmsd_A": values["parent_rmsd"] if valid else "",
            "delta_binder_plddt": delta_plddt,
            "delta_iPAE_A": delta_ipae,
            "delta_binder_RMSD_A": delta_rmsd,
            "absolute_gate_pass": "yes" if absolute else "no",
            "paired_gate_pass": "yes" if paired else "no",
            "action_structure_pass": "yes" if absolute and paired else "no",
        })
    write_rows(args.out_csv.resolve(), output)
    print(
        f"[v1.6-evaluate-actions] candidates={len(output)} "
        f"passed={sum(row['action_structure_pass'] == 'yes' for row in output)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

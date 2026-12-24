"""Run Stage 1, rescreen Stage 2 singletons and pairs, and compile four graphs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rf_peptune.admission import ROBUST, TRIAGE, dual_gate, graphs, make_pair_panel, make_single_panel
from rf_peptune.search import read_csv, write_csv

SCRIPTS = Path(__file__).resolve().parent
THRESHOLD_FLAGS = ("--min-plddt", "--max-ipae", "--max-rmsd",
                   "--min-delta-plddt", "--max-delta-ipae", "--max-delta-rmsd")


def af_panel(panel, folder, model, recycles, thresholds, data_dir):
    if not panel:
        return []
    write_csv(folder / "panel.csv", panel)
    subprocess.run([
        sys.executable, str(SCRIPTS / "run_complex_afcyc_batched.py"),
        "--sequences-csv", str(folder / "panel.csv"), "--out-dir", str(folder),
        "--data-dir", str(data_dir), "--num-recycles", str(recycles), "--models", str(model),
        "--explicit-cyclic-offset",
    ], check=True)
    predictions = folder / "complex_afcyc_results.csv"
    failed = [row["entry_id"] for row in read_csv(predictions) if row["status"] != "ok"]
    if failed:
        raise RuntimeError(f"{folder}: {len(failed)} technical AF-Multimer failures. See {predictions}.")
    evaluated = folder / "evaluated.csv"
    flags = [item for flag, value in zip(THRESHOLD_FLAGS, thresholds) for item in (flag, str(value))]
    subprocess.run([
        sys.executable, str(SCRIPTS / "evaluate_parent_conditioned_actions_v1p6.py"),
        "--afcyc-csv", str(predictions), "--out-csv", str(evaluated), *flags,
    ], check=True)
    return read_csv(evaluated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--af-params", type=Path)
    inputs.add_argument("--screen-records", type=Path, help="Directory containing w1_all.csv and w2_all.csv")
    args = parser.parse_args()
    parents = read_csv(args.parents)
    if not parents or len({row["entry_id"] for row in parents}) != len(parents):
        parser.error("Provide a nonempty parent table with unique entry IDs.")
    if args.af_params and args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Use an empty output directory for fresh AF-Multimer inference.")
    for parent in parents:
        if args.af_params:
            parent["backbone_pdb"] = str((args.parents.parent / parent["backbone_pdb"]).resolve())
    singles = make_single_panel(parents)
    if args.screen_records:
        w1 = read_csv(args.screen_records / "w1_all.csv")
        w2 = read_csv(args.screen_records / "w2_all.csv")
    else:
        stage1 = af_panel(singles, args.out_dir / "stage1", 0, 1, TRIAGE, args.af_params)
        passed = {row["entry_id"] for row in stage1 if row["action_structure_pass"] == "yes"}
        passing_parents = {row["seed_entry_id"] for row in stage1 if row["entry_id"] in passed}
        rescreen = [row for row in singles if row["entry_id"] in passed or
                    (row["pair_role"] == "parent" and row["seed_entry_id"] in passing_parents)]
        w1 = dual_gate(*(af_panel(rescreen, args.out_dir / f"w1_model{model}", model, 3, ROBUST, args.af_params)
                         for model in (0, 1)), "dual_model_action_whitelist_pass")
        pairs = make_pair_panel(parents, w1)
        w2 = dual_gate(*(af_panel(pairs, args.out_dir / f"w2_model{model}", model, 3, ROBUST, args.af_params)
                         for model in (0, 1)), "dual_model_pair_whitelist_pass")
        write_csv(args.out_dir / "w1_all.csv", w1)
        write_csv(args.out_dir / "w2_all.csv", w2)
    write_csv(args.out_dir / "single_panel.csv", singles)
    for mode, rows in graphs(parents, singles, w1, w2).items():
        (args.out_dir / f"graph_{mode}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Run four frozen search trajectories and five controlled readouts."""

import argparse
import json
from contextlib import nullcontext
from collections import defaultdict
from pathlib import Path

from rf_peptune.admission import MODES
from rf_peptune.final_v7.scorer import StrictSharedPepTuneScorer
from rf_peptune.multiobjective_metrics import EmpiricalCalibration
from rf_peptune.peptune_scorer import PepTuneScoreResult
from rf_peptune.readout import chebyshev, feasible, mutation_ids, permeability_directed
from rf_peptune.search import read_csv, read_graph, run_parent, stable_seed, write_csv



class RecordedScores:
    """Read exact frozen scores for offline replay of an archived trajectory."""

    def __init__(self, path):
        self.rows = {}
        for row in read_csv(path):
            values = {key: float(value) if key.endswith("_score") else value
                      for key, value in row.items() if key != "sequence"}
            result = PepTuneScoreResult(**values)
            sequence = row["sequence"]
            if sequence in self.rows:
                raise ValueError(f"Duplicate frozen score: {sequence}")
            self.rows[sequence] = result

    def score(self, sequences):
        return [self.rows[sequence] for sequence in sequences]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parents", "actions", "calibration", "graph-dir", "out-dir"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/paper_search.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--score-cache", type=Path)
    parser.add_argument("--score-table", type=Path, help="Exact frozen scores for offline trajectory replay")
    parser.add_argument("--peptune-root", type=Path)
    parser.add_argument("--peptideclm-path", type=Path)
    parser.add_argument("--parent-id", action="append")
    args = parser.parse_args()

    if args.score_table is None and (args.peptune_root is None or args.peptideclm_path is None):
        parser.error("Provide --score-table or both model asset paths.")
    parents = read_csv(args.parents)
    if args.parent_id:
        parents = [row for row in parents if row["entry_id"] in args.parent_id]
        if {row["entry_id"] for row in parents} != set(args.parent_id):
            parser.error("One or more requested parent IDs are missing.")
    if not parents or len({row["entry_id"] for row in parents}) != len(parents):
        parser.error("Provide a nonempty parent table with unique entry IDs.")
    actions = defaultdict(list)
    for row in read_csv(args.actions):
        actions[row["seed_entry_id"]].append(row)
    reference = defaultdict(list)
    for row in read_csv(args.calibration):
        reference[row["target"]].append(row)
    calibration = {target: EmpiricalCalibration.from_rows(reference[target])
                   for target in {row["target"] for row in parents}}
    config = json.loads(args.config.read_text(encoding="utf-8"))
    graphs = {mode: read_graph(args.graph_dir / f"graph_{mode}.jsonl", mode) for mode in MODES}
    for parent in parents:
        pid = parent["entry_id"]
        if Path(pid).name != pid or pid in {".", ".."} or not pid:
            raise ValueError(f"Unsafe parent identifier: {pid}")
        if len(actions[pid]) != 114 or len({r["action_id"] for r in actions[pid]}) != 114:
            raise ValueError(f"{pid}: expected 114 unique scored singletons")
    endpoints = []
    scoring = nullcontext(RecordedScores(args.score_table)) if args.score_table else StrictSharedPepTuneScorer(
        device=args.device, cache_path=args.score_cache or args.out_dir / "scores.sqlite",
        peptune_root=args.peptune_root.resolve(), peptideclm_path=args.peptideclm_path.resolve(),
    )
    with scoring as scorer:
        for parent in parents:
            pid, target = parent["entry_id"], parent["target"]
            seed = stable_seed(config["protocol_id"], pid)
            for mode in MODES:
                rows, trace = run_parent(
                    parent=parent, action_rows=actions[pid], graph=graphs[mode][pid],
                    calibration=calibration[target], scorer=scorer, seed=seed, config=config,
                )
                for row in rows:
                    row["entry_id"] = "__".join((pid, *mutation_ids(parent["sequence"], row["sequence"])))
                folder = args.out_dir / mode / pid
                write_csv(folder / "candidates.csv", rows)
                (folder / "trace.json").write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
                pool = feasible(rows)
                write_csv(folder / "feasible_pool.csv", pool)
                picks = {mode: chebyshev(rows)}
                if mode == "W1_only":
                    picks["perm_directed"] = permeability_directed(pool)
                for arm, row in picks.items():
                    endpoints.append({
                        **row, "parent_id": pid, "target": target, "arm": arm,
                        "endpoint_available": "yes" if row else "no", "n_scored_states": len(rows),
                        "pool_n_feasible": len(pool), "random_seed": seed,
                    })
    write_csv(args.out_dir / "endpoints.csv", endpoints)


if __name__ == "__main__":
    main()

"""Apply the manuscript readouts to a saved property-scored trajectory."""

import argparse
from collections import defaultdict
from pathlib import Path

from rf_peptune.readout import chebyshev, feasible, mutation_ids, permeability_directed
from rf_peptune.search import read_csv, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--perm-directed", action="store_true", help="Also read out a W1-only trajectory")
    args = parser.parse_args()
    trajectories = defaultdict(list)
    for row in read_csv(args.candidates):
        parent_id = row["seed_entry_id"]
        if not row.get("entry_id"):
            row["entry_id"] = "__".join((parent_id, *mutation_ids(row["seed_sequence"], row["sequence"])))
        trajectories[(parent_id, row["admission_mode"])].append(row)
    output = []
    for (parent_id, mode), candidates in sorted(trajectories.items()):
        pool = feasible(candidates)
        picks = {"chebyshev": chebyshev(candidates)}
        if args.perm_directed and mode.lower() == "w1_only":
            picks["perm_directed"] = permeability_directed(pool)
        for name, row in picks.items():
            output.append({
                **row, "parent_id": parent_id, "source_trajectory": mode, "readout": name,
                "endpoint_available": bool(row), "n_scored_states": len(candidates),
                "pool_n_feasible": len(pool),
            })
    write_csv(args.out, output)


if __name__ == "__main__":
    main()

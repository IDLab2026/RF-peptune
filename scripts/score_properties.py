"""Score cyclic peptides or prepare property-only singleton scores for search."""

import argparse
from collections import defaultdict
from pathlib import Path

from rf_peptune.admission import make_single_panel
from rf_peptune.final_v7.scorer import StrictSharedPepTuneScorer
from rf_peptune.search import read_csv, result_scores, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sequence", action="append")
    inputs.add_argument("--parents", type=Path)
    parser.add_argument("--peptune-root", type=Path, required=True)
    parser.add_argument("--peptideclm-path", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = []
    with StrictSharedPepTuneScorer(
        device=args.device, cache_path=args.cache, peptune_root=args.peptune_root.resolve(),
        peptideclm_path=args.peptideclm_path.resolve(),
    ) as scorer:
        if args.sequence:
            output = [{"sequence": seq, **vars(result)}
                      for seq, result in zip(args.sequence, scorer.score(args.sequence))]
        else:
            panels = defaultdict(list)
            for row in make_single_panel(read_csv(args.parents)):
                panels[row["seed_entry_id"]].append(row)
            for panel in panels.values():
                results = scorer.score([row["sequence"] for row in panel])
                baseline = result_scores(results[0])
                for row, result in zip(panel[1:], results[1:]):
                    output.append({
                        **{key: row[key] for key in ("target", "seed_entry_id", "seed_sequence", "sequence",
                                                      "action_id", "action_position", "parent_residue", "mutant_residue")},
                        **{key: value for key, value in vars(result).items() if key.endswith("_score")},
                        "peptune_input_mode": result.peptune_input_mode,
                        **{f"delta_{head}": value - baseline[head] for head, value in result_scores(result).items()},
                    })
    write_csv(args.out, output)


if __name__ == "__main__":
    main()

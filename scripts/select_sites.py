"""Append six manuscript-selected mutable sites to a parent manifest."""

import argparse
from pathlib import Path

from rf_peptune.search import read_csv, write_csv
from rf_peptune.sites import safe_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read_csv(args.parents)
    for row in rows:
        backbone = (args.parents.parent / row["backbone_pdb"]).resolve()
        sites = safe_positions(backbone, row["sequence"])
        if len(sites) != 6:
            raise ValueError(f"{row['entry_id']}: backbone does not provide six mutable sites")
        row["mutable_positions"] = ",".join(map(str, sites))
        row["backbone_pdb"] = str(backbone)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()

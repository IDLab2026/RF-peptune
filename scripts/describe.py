"""Compute manuscript RDKit descriptors for canonical cyclic peptides."""

import argparse
from pathlib import Path

from rf_peptune.chemistry import descriptors
from rf_peptune.search import read_csv, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sequence", action="append")
    inputs.add_argument("--input", type=Path, help="CSV with a sequence column")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sequences = args.sequence or [row["sequence"] for row in read_csv(args.input)]
    write_csv(args.out, (descriptors(seq.strip().upper()) for seq in dict.fromkeys(sequences)))


if __name__ == "__main__":
    main()

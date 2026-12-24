"""Generate Boltz-2 input or evaluate closure and receptor-aligned peptide geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from rf_peptune.boltz import geometry_metrics


def coordinates(path, receptor, peptide):
    import gemmi

    model = gemmi.read_structure(str(path))[0]
    arrays = []
    for chain_id in (receptor, peptide):
        chain = list(model[chain_id])
        if not chain:
            raise ValueError(f"Empty chain {chain_id} in {path}")
        positions = [residue["CA"][0].pos for residue in chain]
        arrays.append(np.asarray([(pos.x, pos.y, pos.z) for pos in positions], dtype=float))
    peptide_residues = list(model[peptide])
    terminal = peptide_residues[-1]["C"][0].pos.dist(peptide_residues[0]["N"][0].pos)
    return arrays[0], arrays[1], float(terminal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--receptor-sequence", required=True)
    prepare.add_argument("--peptide-sequence", required=True)
    prepare.add_argument("--receptor-template", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--parent", type=Path, required=True)
    evaluate.add_argument("--receptor-chain", default="A")
    evaluate.add_argument("--peptide-chain", default="B")
    evaluate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        seq = args.peptide_sequence
        config = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": args.receptor_sequence, "msa": "empty"}},
                {"protein": {"id": "B", "sequence": seq, "msa": "empty", "cyclic": True}},
            ],
            "constraints": [{"bond": {"atom1": ["B", len(seq), "C"], "atom2": ["B", 1, "N"]}}],
            "templates": [{"pdb": str(args.receptor_template.resolve()), "chain_id": "A", "template_id": "A1"}],
        }
        args.out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return
    rec, pep, terminal = coordinates(args.model, args.receptor_chain, args.peptide_chain)
    ref_rec, ref_pep, parent_terminal = coordinates(args.parent, args.receptor_chain, args.peptide_chain)
    metrics = geometry_metrics(rec, pep, ref_rec, ref_pep)
    metrics.update(boltz2_terminal_cn_A=terminal, boltz2_parent_terminal_cn_A=parent_terminal,
                   boltz2_closed_le_1p5A=terminal <= 1.5,
                   pose_retained=terminal <= 1.5 and metrics["boltz2_registered_rmsd_A"] < 3)
    args.out.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

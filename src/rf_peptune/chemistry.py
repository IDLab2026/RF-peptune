"""Residue-indexed head-to-tail cyclization and 2D descriptors."""

from rdkit import Chem
from rdkit.Chem import Crippen, rdMolDescriptors

from .peptune_scorer import aa_sequence_to_head_tail_cyclic_smiles


def indexed_cyclization(sequence):
    """Verify the canonical converter against independently indexed terminal atoms."""
    linear = Chem.MolFromSequence(sequence)
    if linear is None:
        raise ValueError(f"No residue-indexed molecule for {sequence}")
    indexes = {}
    for atom in linear.GetAtoms():
        info = atom.GetPDBResidueInfo()
        key = info.GetResidueNumber(), info.GetName().strip()
        if key in indexes:
            raise ValueError(f"Duplicate residue atom identity for {sequence}: {key}")
        indexes[key] = atom.GetIdx()
    first, last, oxygen = indexes[(1, "N")], indexes[(len(sequence), "C")], indexes[(len(sequence), "OXT")]
    molecule = Chem.RWMol(linear)
    molecule.RemoveAtom(oxygen)
    first -= int(oxygen < first)
    last -= int(oxygen < last)
    molecule.AddBond(last, first, Chem.BondType.SINGLE)
    full = molecule.GetMol()
    Chem.SanitizeMol(full)
    terminal_bond = full.GetBondBetweenAtoms(first, last)
    if terminal_bond is None or not terminal_bond.IsInRing() or terminal_bond.GetBondType() != Chem.BondType.SINGLE:
        raise ValueError(f"Terminal bond failed verification for {sequence}")
    canonical = aa_sequence_to_head_tail_cyclic_smiles(sequence)
    if Chem.MolToSmiles(full, isomericSmiles=True) != canonical:
        raise ValueError(f"Canonical cyclizer differs from the verified residue-indexed bond: {sequence}")
    return canonical, full

def descriptors(sequence):
    smiles, molecule = indexed_cyclization(sequence)
    return {
        "sequence": sequence, "cyclized_smiles": smiles, "rdkit_conn_verified": True,
        "tpsa_A2": rdMolDescriptors.CalcTPSA(molecule), "hbd": rdMolDescriptors.CalcNumHBD(molecule),
        "hba": rdMolDescriptors.CalcNumHBA(molecule), "clogp": Crippen.MolLogP(molecule),
        "net_charge_ph74": sequence.count("K") + sequence.count("R") - sequence.count("D") - sequence.count("E"),
        "rdkit_input_formal_charge": Chem.GetFormalCharge(molecule),
        "heavy_atom_count": molecule.GetNumHeavyAtoms(), "n_methylated_count": 0,
    }

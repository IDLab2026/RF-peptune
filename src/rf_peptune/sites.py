"""Select mutable sites using the manuscript position-safety rule."""

from pathlib import Path

from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

def residue_structure_features(path: Path, chain_id: str = "B") -> dict[int, dict[str, float]]:
    structure = PDBParser(QUIET=True).get_structure("parent", str(path))
    ShrakeRupley().compute(structure, level="R")
    model = next(structure.get_models())
    chain = model[chain_id]
    residues = [residue for residue in chain if residue.id[0] == " "]
    target_atoms = [
        atom for chain_item in model for residue in chain_item
        if chain_item.id != chain_id
        for atom in residue
        if atom.element != "H"
    ]
    out: dict[int, dict[str, float]] = {}
    count = len(residues)
    for index, residue in enumerate(residues, start=1):
        aa = AA3_TO_AA1.get(residue.resname, "G")
        rsa = min(1.0, float(getattr(residue, "sasa", 0.0)) / MAX_ASA[aa])
        sidechain = [
            atom for atom in residue
            if atom.element != "H" and atom.name not in {"N", "CA", "C", "O", "OXT"}
        ]
        if not sidechain:
            sidechain = [atom for atom in residue if atom.name == "CA"]
        target_distance = min(
            (float(atom - target) for atom in sidechain for target in target_atoms),
            default=20.0,
        )
        contacts: set[int] = set()
        for other_index, other in enumerate(residues, start=1):
            cyclic_adjacent = {index - 1, index + 1}
            if index == 1:
                cyclic_adjacent.add(count)
            elif index == count:
                cyclic_adjacent.add(1)
            if other_index == index or other_index in cyclic_adjacent:
                continue
            other_atoms = [atom for atom in other if atom.element != "H"]
            if any(float(atom - other_atom) <= 4.5 for atom in sidechain for other_atom in other_atoms):
                contacts.add(other_index)
        safety = (
            0.50 * rsa
            + 0.30 * (1.0 - min(1.0, len(contacts) / 4.0))
            + 0.20 * min(1.0, target_distance / 10.0)
        )
        out[index] = {
            "rsa": rsa,
            "intrapeptide_contact_count": float(len(contacts)),
            "target_distance_A": target_distance,
            "position_safety": safety,
        }
    return out


def safe_positions(pdb: Path, sequence: str, count: int = 6) -> list[int]:
    features = residue_structure_features(pdb, chain_id="B")
    ordinary = [
        (position, values)
        for position, values in features.items()
        if sequence[position - 1] not in "GP"
    ]
    ordinary.sort(key=lambda item: (item[1]["position_safety"], -item[0]), reverse=True)
    positions = [position for position, _ in ordinary[:count]]
    if len(positions) < count:
        remaining = sorted(
            (item for item in features.items() if item[0] not in positions),
            key=lambda item: (item[1]["position_safety"], -item[0]),
            reverse=True,
        )
        positions.extend(position for position, _ in remaining[: count - len(positions)])
    return sorted(positions)

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


PEPTUNE_ROOT = Path(os.environ.get("PEPTUNE_ROOT", "models/PepTune"))
LOCAL_PEPTIDECLM = Path(os.environ.get("PEPTIDECLM_PATH", "models/PeptideCLM-23M-all"))


@dataclass(frozen=True)
class PepTuneScoreResult:
    peptune_input: str
    peptune_input_mode: str
    peptune_permeability_score: float | None
    peptune_solubility_score: float | None
    peptune_nonfouling_score: float | None
    peptune_low_hemolysis_score: float | None
    peptune_model_status: str
    peptune_error: str = ""


def aa_sequence_to_linear_smiles(seq: str) -> str:
    """Convert an AA sequence to a linear peptide SMILES with RDKit.

    This is an adapter for PepTune's SMILES-oriented tokenizer. It is not a
    head-to-tail cyclic peptide representation, so downstream tables must label
    it as `linear_peptide_smiles_adapter`.
    """

    try:
        from rdkit import Chem
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("RDKit is required to convert AA sequence to peptide SMILES") from exc

    mol = Chem.MolFromSequence(seq.strip().upper())
    if mol is None:
        raise ValueError(f"RDKit could not convert AA sequence to peptide molecule: {seq}")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _pdb_atom_name(atom: object) -> str:
    info = atom.GetPDBResidueInfo()
    return "" if info is None else info.GetName().strip()


def _pdb_residue_number(atom: object) -> int | None:
    info = atom.GetPDBResidueInfo()
    return None if info is None else int(info.GetResidueNumber())


def _find_backbone_atom(mol: object, residue_number: int, atom_name: str) -> int:
    for atom in mol.GetAtoms():
        if _pdb_residue_number(atom) == residue_number and _pdb_atom_name(atom) == atom_name:
            return int(atom.GetIdx())
    raise ValueError(f"Could not find residue {residue_number} backbone atom {atom_name}")


def aa_sequence_to_head_tail_cyclic_smiles(seq: str) -> str:
    """Convert an AA sequence to a head-to-tail cyclic peptide SMILES.

    RDKit's `MolFromSequence` creates a normal linear peptide with an N terminus
    and a C-terminal carboxylate. To make the real cyclic-peptide adapter used by
    PepTune, we remove the terminal OXT atom and add the missing amide bond
    between the last residue carbonyl carbon and the first residue backbone N.
    """

    try:
        from rdkit import Chem
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("RDKit is required to convert AA sequence to peptide SMILES") from exc

    cleaned = seq.strip().upper()
    if len(cleaned) < 2:
        raise ValueError("Head-to-tail cyclic peptide SMILES requires at least two residues")

    mol = Chem.MolFromSequence(cleaned)
    if mol is None:
        raise ValueError(f"RDKit could not convert AA sequence to peptide molecule: {seq}")

    residue_numbers = sorted({num for atom in mol.GetAtoms() if (num := _pdb_residue_number(atom)) is not None})
    if len(residue_numbers) != len(cleaned):
        raise ValueError(
            f"RDKit residue count ({len(residue_numbers)}) does not match sequence length ({len(cleaned)})"
        )

    first_residue = residue_numbers[0]
    last_residue = residue_numbers[-1]
    n_term = _find_backbone_atom(mol, first_residue, "N")
    c_term = _find_backbone_atom(mol, last_residue, "C")

    oxt = None
    for atom in mol.GetAtoms():
        if _pdb_residue_number(atom) == last_residue and _pdb_atom_name(atom) == "OXT":
            oxt = int(atom.GetIdx())
            break
    if oxt is None:
        raise ValueError("Could not find C-terminal OXT atom needed for head-to-tail cyclization")

    rw_mol = Chem.RWMol(mol)
    rw_mol.RemoveAtom(oxt)
    if oxt < n_term:
        n_term -= 1
    if oxt < c_term:
        c_term -= 1

    if rw_mol.GetBondBetweenAtoms(c_term, n_term) is not None:
        raise ValueError("Terminal atoms are already bonded; cannot add cyclization bond")
    rw_mol.AddBond(c_term, n_term, Chem.BondType.SINGLE)

    cyclic = rw_mol.GetMol()
    Chem.SanitizeMol(cyclic)
    return Chem.MolToSmiles(cyclic, isomericSmiles=True)


class PepTuneScorer:
    """Optional adapter around the local PepTune scoring models.

    The local PepTune scoring functions are XGBoost heads over PeptideCLM
    embeddings and a SMILES tokenizer. RF-PepTune seeds are AA strings, so this
    adapter converts them to head-to-tail cyclic peptide SMILES before scoring.
    This is still a computational model score, not an experimental property
    measurement, but the molecular input now matches the cyclic-peptide task
    much better than the older linear peptide adapter.
    """

    def __init__(
        self,
        *,
        peptune_root: Path = PEPTUNE_ROOT,
        peptideclm_path: Path = LOCAL_PEPTIDECLM,
        device: str | None = None,
        input_mode: str = "cyclic",
    ) -> None:
        self.peptune_root = peptune_root
        self.peptideclm_path = peptideclm_path
        self.device_arg = device
        self.input_mode = input_mode
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        peptune_src = self.peptune_root.resolve() / "src"
        if str(peptune_src) not in sys.path:
            sys.path.insert(0, str(peptune_src))

        import torch
        import transformers.utils.import_utils as transformers_import_utils

        # PepTune only needs the SMILES/text RoFormer.  A broken optional
        # torchvision install can otherwise make transformers fail during
        # import, even though no vision model is used here.
        transformers_import_utils._torchvision_available = False
        from transformers import AutoModelForMaskedLM
        from tokenizer.my_tokenizers import SMILES_SPE_Tokenizer

        if self.device_arg:
            device = torch.device(self.device_arg)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        tokenizer = SMILES_SPE_Tokenizer(
            str(peptune_src / "tokenizer/new_vocab.txt"),
            str(peptune_src / "tokenizer/new_splits.txt"),
        )
        emb_model = AutoModelForMaskedLM.from_pretrained(str(self.peptideclm_path)).roformer.to(device).eval()

        permeability_mod = importlib.import_module("scoring.functions.permeability")
        solubility_mod = importlib.import_module("scoring.functions.solubility")
        hemolysis_mod = importlib.import_module("scoring.functions.hemolysis")
        nonfouling_mod = importlib.import_module("scoring.functions.nonfouling")

        self.permeability = permeability_mod.Permeability(
            tokenizer=tokenizer,
            base_path=str(self.peptune_root),
            device=device,
            emb_model=emb_model,
        )
        self.solubility = solubility_mod.Solubility(
            tokenizer=tokenizer,
            base_path=str(self.peptune_root),
            device=device,
            emb_model=emb_model,
        )
        self.hemolysis = hemolysis_mod.Hemolysis(
            tokenizer=tokenizer,
            base_path=str(self.peptune_root),
            device=device,
            emb_model=emb_model,
        )
        self.nonfouling = nonfouling_mod.Nonfouling(
            tokenizer=tokenizer,
            base_path=str(self.peptune_root),
            device=device,
            emb_model=emb_model,
        )
        self._loaded = True

    def score(self, seqs: Iterable[str]) -> list[PepTuneScoreResult]:
        seq_list = [seq.strip().upper() for seq in seqs]
        smiles: list[str] = []
        modes: list[str] = []
        for seq in seq_list:
            if self.input_mode == "linear":
                smiles.append(aa_sequence_to_linear_smiles(seq))
                modes.append("linear_peptide_smiles_adapter")
                continue
            try:
                smiles.append(aa_sequence_to_head_tail_cyclic_smiles(seq))
                modes.append("head_tail_cyclic_peptide_smiles")
            except Exception:
                smiles.append(aa_sequence_to_linear_smiles(seq))
                modes.append("linear_peptide_smiles_fallback")

        self._load()
        permeability = np.asarray(self.permeability(smiles), dtype=float)
        solubility = np.asarray(self.solubility(smiles), dtype=float)
        low_hemolysis = np.asarray(self.hemolysis(smiles), dtype=float)
        nonfouling = np.asarray(self.nonfouling(smiles), dtype=float)

        out: list[PepTuneScoreResult] = []
        for i, smi in enumerate(smiles):
            out.append(
                PepTuneScoreResult(
                    peptune_input=smi,
                    peptune_input_mode=modes[i],
                    peptune_permeability_score=float(permeability[i]),
                    peptune_solubility_score=float(solubility[i]),
                    peptune_nonfouling_score=float(nonfouling[i]),
                    peptune_low_hemolysis_score=float(low_hemolysis[i]),
                    peptune_model_status="ok",
                )
            )
        return out


def score_sequences_safe(
    seqs: Iterable[str], *, device: str | None = None, input_mode: str = "cyclic"
) -> list[PepTuneScoreResult]:
    seq_list = list(seqs)
    try:
        return PepTuneScorer(device=device, input_mode=input_mode).score(seq_list)
    except Exception as exc:
        return [
            PepTuneScoreResult(
                peptune_input="",
                peptune_input_mode="unavailable",
                peptune_permeability_score=None,
                peptune_solubility_score=None,
                peptune_nonfouling_score=None,
                peptune_low_hemolysis_score=None,
                peptune_model_status="error",
                peptune_error=f"{type(exc).__name__}: {exc}",
            )
            for _ in seq_list
        ]


def result_to_dict(result: PepTuneScoreResult) -> dict[str, str]:
    def fmt(value: float | None) -> str:
        return "" if value is None else f"{value:.6f}"

    return {
        "peptune_input": result.peptune_input,
        "peptune_input_mode": result.peptune_input_mode,
        "peptune_permeability_score": fmt(result.peptune_permeability_score),
        "peptune_solubility_score": fmt(result.peptune_solubility_score),
        "peptune_nonfouling_score": fmt(result.peptune_nonfouling_score),
        "peptune_low_hemolysis_score": fmt(result.peptune_low_hemolysis_score),
        "peptune_model_status": result.peptune_model_status,
        "peptune_error": result.peptune_error,
    }

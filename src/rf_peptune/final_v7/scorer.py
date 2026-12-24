"""Strict cyclic PepTune scorer with one shared embedding per molecule."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from rf_peptune.peptune_scorer import (
    PEPTUNE_ROOT,
    LOCAL_PEPTIDECLM,
    PepTuneScoreResult,
    PepTuneScorer,
    aa_sequence_to_head_tail_cyclic_smiles,
)


SCORER_VERSION = "strict_shared_embedding_v1"


class StrictSharedPepTuneScorer:
    """Numerically equivalent four-head scoring without repeated embeddings."""

    def __init__(
        self,
        *,
        device: str | None = None,
        cache_path: Path | None = None,
        peptune_root: Path = PEPTUNE_ROOT,
        peptideclm_path: Path = LOCAL_PEPTIDECLM,
    ) -> None:
        self.backend = PepTuneScorer(
            device=device,
            input_mode="cyclic",
            peptune_root=peptune_root,
            peptideclm_path=peptideclm_path,
        )
        self.cache_path = cache_path
        self._memory: dict[str, PepTuneScoreResult] = {}
        self._connection: sqlite3.Connection | None = None
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(cache_path)
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS scores (
                    scorer_version TEXT NOT NULL,
                    sequence TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (scorer_version, sequence)
                )
                """
            )
            self._connection.commit()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "StrictSharedPepTuneScorer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def score(self, sequences: Iterable[str]) -> list[PepTuneScoreResult]:
        sequence_list = [sequence.strip().upper() for sequence in sequences]
        unique = list(dict.fromkeys(sequence_list))
        missing = [sequence for sequence in unique if self._get(sequence) is None]
        if missing:
            self._score_missing(missing)
        return [self._require(sequence) for sequence in sequence_list]

    def _score_missing(self, sequences: list[str]) -> None:
        import xgboost as xgb

        smiles = [aa_sequence_to_head_tail_cyclic_smiles(sequence) for sequence in sequences]
        self.backend._load()
        embeddings = self.backend.permeability.generate_embeddings(smiles)
        matrix = xgb.DMatrix(embeddings)
        permeability = np.asarray(self.backend.permeability.predictor.predict(matrix), dtype=float)
        solubility = np.asarray(self.backend.solubility.predictor.predict(matrix), dtype=float)
        nonfouling = np.asarray(self.backend.nonfouling.predictor.predict(matrix), dtype=float)
        low_hemolysis = 1.0 - np.asarray(
            self.backend.hemolysis.predictor.predict(matrix), dtype=float
        )
        for index, sequence in enumerate(sequences):
            result = PepTuneScoreResult(
                peptune_input=smiles[index],
                peptune_input_mode="head_tail_cyclic_peptide_smiles_strict",
                peptune_permeability_score=float(permeability[index]),
                peptune_solubility_score=float(solubility[index]),
                peptune_nonfouling_score=float(nonfouling[index]),
                peptune_low_hemolysis_score=float(low_hemolysis[index]),
                peptune_model_status="ok",
            )
            self._put(sequence, result)

    def _get(self, sequence: str) -> PepTuneScoreResult | None:
        if sequence in self._memory:
            return self._memory[sequence]
        if self._connection is None:
            return None
        row = self._connection.execute(
            "SELECT payload FROM scores WHERE scorer_version=? AND sequence=?",
            (SCORER_VERSION, sequence),
        ).fetchone()
        if row is None:
            return None
        result = PepTuneScoreResult(**json.loads(row[0]))
        self._memory[sequence] = result
        return result

    def _require(self, sequence: str) -> PepTuneScoreResult:
        result = self._get(sequence)
        if result is None:
            raise KeyError(sequence)
        return result

    def _put(self, sequence: str, result: PepTuneScoreResult) -> None:
        self._memory[sequence] = result
        if self._connection is None:
            return
        self._connection.execute(
            "INSERT OR REPLACE INTO scores VALUES (?, ?, ?)",
            (SCORER_VERSION, sequence, json.dumps(result.__dict__, sort_keys=True)),
        )
        self._connection.commit()

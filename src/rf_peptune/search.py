#!/usr/bin/env python3
"""Run one arm of the frozen, structure-blind hard-admission ablation.

The runtime consumes a sanitized PepTune single-action table and a minimal
admission graph.  Structural evidence can affect graph reachability only.  No
structural metric or structure-derived prior is accepted by this runner.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rf_peptune.final_v7.objectives import default_final_goal_specs  # noqa: E402
from rf_peptune.final_v7.scorer import (  # noqa: E402
    SCORER_VERSION,
)
from rf_peptune.final_v7.search import (  # noqa: E402
    ConstrainedEvaluation,
    PredictedEvaluation,
    ReversibleSequenceEnvironment,
)
from rf_peptune.final_v8.search import StructureFeasibleSequenceParetoMCTS  # noqa: E402
from rf_peptune.final_v9.objectives import BalancedFourObjectiveProfile  # noqa: E402
from rf_peptune.multiobjective_metrics import (  # noqa: E402
    EmpiricalCalibration,
    OBJECTIVES,
    RAW_COLUMNS,
)


ALLOWED_GRAPH_FIELDS = frozenset(
    {
        "parent_id",
        "admission_mode",
        "allowed_action_ids",
        "pair_rule",
        "allowed_pairs",
    }
)
ALLOWED_PAIR_RULES = frozenset({"all_cross_position", "explicit_pair_complete"})
TRADEOFF_CONFIG = {
    "MDM2": {"primary_floor": 0.05, "primary_sum_floor": 0.05, "no_harm_floor": -0.02},
    "GABARAP": {"primary_floor": 0.02, "primary_sum_floor": 0.02, "no_harm_floor": -0.02},
    "MCL1": {"primary_floor": 0.03, "primary_sum_floor": 0.03, "no_harm_floor": -0.02},
}
PROFILE_MINIMUM_RAW_DELTA = {"MDM2": 0.05, "GABARAP": 0.01, "MCL1": 0.02}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["entry_id"])
        writer.writeheader()
        writer.writerows(materialized)


def read_graph(path: Path, expected_mode: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            unknown = set(row) - ALLOWED_GRAPH_FIELDS
            if unknown:
                raise ValueError(f"graph line {line_number} contains forbidden fields: {sorted(unknown)}")
            missing = ALLOWED_GRAPH_FIELDS - set(row)
            if missing:
                raise ValueError(f"graph line {line_number} is missing fields: {sorted(missing)}")
            if row["admission_mode"] != expected_mode:
                raise ValueError("graph admission mode does not match runtime manifest")
            if row["pair_rule"] not in ALLOWED_PAIR_RULES:
                raise ValueError(f"unknown pair rule: {row['pair_rule']}")
            parent_id = str(row["parent_id"])
            if parent_id in output:
                raise ValueError(f"duplicate graph parent: {parent_id}")
            output[parent_id] = row
    return output


class HardAdmissionEnvironment(ReversibleSequenceEnvironment):
    """Sequence environment governed only by compiled action/pair topology."""

    def __init__(
        self,
        *,
        allowed_actions: Sequence[tuple[int, str]],
        pair_rule: str,
        allowed_pairs: Sequence[Sequence[tuple[int, str]]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.allowed_actions = frozenset((int(position), str(residue)) for position, residue in allowed_actions)
        self.pair_rule = pair_rule
        self.allowed_pairs = frozenset(
            frozenset((int(position), str(residue)) for position, residue in pair)
            for pair in allowed_pairs
        )
        if self.pair_rule not in ALLOWED_PAIR_RULES:
            raise ValueError(f"unsupported pair rule: {self.pair_rule}")
        if any(len(pair) != 2 for pair in self.allowed_pairs):
            raise ValueError("every explicit pair must contain two distinct actions")
        if any(not pair <= self.allowed_actions for pair in self.allowed_pairs):
            raise ValueError("explicit pair references a non-admitted action")

    def state_is_admitted(self, state: str) -> bool:
        actions = self.actions_from_parent(state)
        if not all(action in self.allowed_actions for action in actions):
            return False
        if self.pair_rule == "explicit_pair_complete":
            return all(
                frozenset(pair) in self.allowed_pairs
                for pair in itertools.combinations(actions, 2)
            )
        return True

    def neighbors(self, state: str) -> list[str]:
        return [candidate for candidate in super().neighbors(state) if self.state_is_admitted(candidate)]


def raw_scores(row: Mapping[str, Any]) -> dict[str, float]:
    return {name: float(row[RAW_COLUMNS[name]]) for name in OBJECTIVES}


def result_scores(result: Any) -> dict[str, float]:
    values = {
        "permeability": result.peptune_permeability_score,
        "solubility": result.peptune_solubility_score,
        "nonfouling": result.peptune_nonfouling_score,
        "low_hemolysis": result.peptune_low_hemolysis_score,
    }
    if result.peptune_model_status != "ok" or any(value is None for value in values.values()):
        raise RuntimeError(result.peptune_error or "PepTune returned an incomplete score")
    return {name: float(value) for name, value in values.items()}


def parent_scores_from_actions(rows: Sequence[Mapping[str, str]]) -> dict[str, float]:
    if not rows:
        raise ValueError("parent has no sanitized action rows")
    output: dict[str, float] = {}
    for name in OBJECTIVES:
        values = [float(row[RAW_COLUMNS[name]]) - float(row[f"delta_{name}"]) for row in rows]
        if max(values) - min(values) > 1e-10:
            raise ValueError(f"inconsistent inferred parent {name} score")
        output[name] = values[0]
    return output


def relative_metrics(
    scores: Mapping[str, float], parent_scores: Mapping[str, float], target: str
) -> dict[str, Any]:
    config = TRADEOFF_CONFIG[target]
    deltas = {name: float(scores[name]) - float(parent_scores[name]) for name in OBJECTIVES}
    primary = (deltas["permeability"], deltas["solubility"])
    violation = (
        sum(max(0.0, config["no_harm_floor"] - value) / 0.02 for value in deltas.values())
        + max(0.0, config["primary_floor"] - max(primary)) / config["primary_floor"]
        + max(0.0, config["primary_sum_floor"] - sum(primary)) / config["primary_sum_floor"]
    )
    return {
        "relative_tradeoff_constraint_violation": violation,
        "relative_tradeoff_feasible": "yes" if violation <= 1e-12 else "no",
        "primary_best_delta": max(primary),
        "primary_sum_delta": sum(primary),
        "no_harm_minimum_delta": min(deltas.values()),
        "no_harm_margin": min(deltas.values()) - config["no_harm_floor"],
        "primary_floor": config["primary_floor"],
        "primary_sum_floor": config["primary_sum_floor"],
        "no_harm_floor": config["no_harm_floor"],
    }


def action_label(parent: str, action: tuple[int, str]) -> str:
    position, residue = action
    return f"{parent[position - 1]}{position}{residue}"


def neutral_candidate_metadata(state: str, environment: HardAdmissionEnvironment) -> dict[str, Any]:
    actions = environment.actions_from_parent(state)
    labels = [action_label(environment.parent, action) for action in actions]
    return {
        "sequence": state,
        "depth": len(actions),
        "mutation": ";".join(labels) if labels else "WT",
        "actions": ";".join(labels),
        "neutral_search_prior": 1.0,
        "structure_evidence_used_for_ranking": "no",
    }


def additive_prediction(
    state: str,
    environment: HardAdmissionEnvironment,
    parent_scores: Mapping[str, float],
    single_scores: Mapping[tuple[int, str], Mapping[str, float]],
    pair_residuals: Mapping[tuple[tuple[int, str], ...], Mapping[str, float]],
) -> dict[str, float]:
    scores = dict(parent_scores)
    actions = environment.actions_from_parent(state)
    for action in actions:
        values = single_scores[action]
        for name in OBJECTIVES:
            scores[name] += float(values[name]) - float(parent_scores[name])
    for pair in itertools.combinations(actions, 2):
        residual = pair_residuals.get(tuple(sorted(pair)))
        if residual:
            for name in OBJECTIVES:
                scores[name] += float(residual[name])
    for name in ("solubility", "nonfouling", "low_hemolysis"):
        scores[name] = max(0.0, min(1.0, scores[name]))
    return scores


def run_parent(
    *,
    parent: Mapping[str, str],
    action_rows: Sequence[Mapping[str, str]],
    graph: Mapping[str, Any],
    calibration: EmpiricalCalibration,
    scorer: Any,
    seed: int,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sequence = parent["sequence"]
    target = parent["target"]
    positions = tuple(int(value) for value in parent["mutable_positions"].split(",") if value)
    action_by_id = {
        row["action_id"]: (int(row["action_position"]), row["mutant_residue"])
        for row in action_rows
    }
    allowed_ids = list(graph["allowed_action_ids"])
    if any(action_id not in action_by_id for action_id in allowed_ids):
        raise KeyError(f"compiled graph references an unknown action for {parent['entry_id']}")
    allowed_actions = [action_by_id[action_id] for action_id in allowed_ids]
    explicit_pairs = [
        (action_by_id[left], action_by_id[right]) for left, right in graph["allowed_pairs"]
    ]
    environment = HardAdmissionEnvironment(
        parent=sequence,
        mutable_positions=positions,
        alphabet=tuple("ACDEFGHIKLMNPQRSTVWY"),
        max_hamming=int(config["maximum_mutation_depth"]),
        allowed_actions=allowed_actions,
        pair_rule=str(graph["pair_rule"]),
        allowed_pairs=explicit_pairs,
    )

    row_by_action = {action_by_id[row["action_id"]]: row for row in action_rows}
    parent_scores = parent_scores_from_actions(action_rows)
    profile = BalancedFourObjectiveProfile.from_scores(
        parent_scores,
        default_final_goal_specs(),
        calibration,
        minimum_raw_delta=PROFILE_MINIMUM_RAW_DELTA[target],
        delta_violation_scale=0.05,
    )
    single_scores = {action: raw_scores(row) for action, row in row_by_action.items()}
    property_pair_residuals: dict[tuple[tuple[int, str], ...], dict[str, float]] = {}

    def metrics(scores: Mapping[str, float]) -> dict[str, Any]:
        return relative_metrics(scores, parent_scores, target)

    def decorate(state: str, scores: Mapping[str, float], input_mode: str) -> dict[str, Any]:
        deltas = {name: float(scores[name]) - float(parent_scores[name]) for name in OBJECTIVES}
        row = {
            **neutral_candidate_metadata(state, environment),
            "target": target,
            "seed_entry_id": parent["entry_id"],
            "seed_sequence": sequence,
            "admission_mode": graph["admission_mode"],
            "peptune_input_mode": input_mode,
            "peptune_scorer_version": SCORER_VERSION,
            **{RAW_COLUMNS[name]: float(scores[name]) for name in OBJECTIVES},
            **{f"delta_{name}": value for name, value in deltas.items()},
            "min_raw_delta": min(deltas.values()),
            "mean_raw_delta": sum(deltas.values()) / len(deltas),
            **metrics(scores),
        }
        row["four_objective_positive"] = "yes" if min(deltas.values()) > 0.0 else "no"
        return row

    def predict(state: str) -> PredictedEvaluation:
        scores = additive_prediction(
            state, environment, parent_scores, single_scores, property_pair_residuals
        )
        return PredictedEvaluation(
            profile.objective_vector(scores),
            float(metrics(scores)["relative_tradeoff_constraint_violation"]),
            1.0,
        )

    def evaluate(state: str) -> ConstrainedEvaluation:
        result = scorer.score([state])[0]
        scores = result_scores(result)
        actions = environment.actions_from_parent(state)
        if len(actions) == 2:
            additive = additive_prediction(state, environment, parent_scores, single_scores, {})
            property_pair_residuals[tuple(sorted(actions))] = {
                name: scores[name] - additive[name] for name in OBJECTIVES
            }
        row = decorate(state, scores, result.peptune_input_mode)
        return ConstrainedEvaluation(
            state,
            state,
            profile.objective_vector(scores),
            float(row["relative_tradeoff_constraint_violation"]),
            row,
        )

    def single_evaluation(action: tuple[int, str]) -> ConstrainedEvaluation:
        source = row_by_action[action]
        state = source["sequence"]
        scores = single_scores[action]
        row = decorate(state, scores, source["peptune_input_mode"])
        return ConstrainedEvaluation(
            state,
            state,
            profile.objective_vector(scores),
            float(row["relative_tradeoff_constraint_violation"]),
            row,
        )

    search = StructureFeasibleSequenceParetoMCTS(
        environment=environment,
        objective_count=4,
        evaluate=evaluate,
        predict=predict,
        reference_point=profile.reference_point,
        upper_point=profile.upper_point,
        exploration=float(config["mcts"]["exploration_constant"]),
        widening_k=float(config["mcts"]["progressive_widening_k"]),
        widening_alpha=float(config["mcts"]["progressive_widening_alpha"]),
        max_tree_depth=int(config["mcts"]["maximum_tree_depth"]),
        archive_size=int(config["mcts"]["archive_capacity"]),
        archive_epsilon=float(config["mcts"]["archive_epsilon"]),
        hypervolume_samples=int(config["mcts"]["hypervolume_samples"]),
        infeasible_exploration_rate=float(config["mcts"]["infeasible_exploration_rate"]),
        quality_key=lambda item: (
            (item.payload or {}).get("relative_tradeoff_feasible") == "yes",
            float((item.payload or {}).get("primary_sum_delta", -100.0)),
            float((item.payload or {}).get("mean_raw_delta", -100.0)),
            item.key,
        ),
        seed=seed,
    )
    reference = (0.0, 0.0, 0.0, 0.0)
    search.add_reference(ConstrainedEvaluation(sequence, sequence, reference, 0.0))
    search.add_root(
        ConstrainedEvaluation(
            sequence,
            sequence,
            reference,
            float(metrics(parent_scores)["relative_tradeoff_constraint_violation"]),
            {
                "target": target,
                "seed_entry_id": parent["entry_id"],
                "sequence": sequence,
                "depth": 0,
                "neutral_search_prior": 1.0,
            },
        )
    )
    for action in sorted(allowed_actions):
        search.add_seed_child(sequence, single_evaluation(action), count_budget=True)
    result = search.run(int(config["property_query_cap_per_parent"]))
    rows = [dict(item.payload) for item in result.evaluations]
    trace = {
        **result.trace,
        "protocol": "clean_hard_admission_ablation_v1",
        "admission_mode": graph["admission_mode"],
        "parent_id": parent["entry_id"],
        "random_seed": seed,
        "structure_soft_prior": 1.0,
        "structure_evidence_used_for_ranking": False,
        "allowed_action_count": len(allowed_actions),
        "allowed_pair_count": (
            len(environment.allowed_pairs)
            if environment.pair_rule == "explicit_pair_complete"
            else "all_cross_position"
        ),
        "property_evaluation_cap": int(config["property_query_cap_per_parent"]),
        "property_evaluations_used": len(rows),
        "graph_exhausted_before_cap": len(rows) < int(config["property_query_cap_per_parent"]),
        "no_reachable_candidate_endpoint": not any(int(row["depth"]) >= 2 for row in rows),
        "property_pair_residual_count": len(property_pair_residuals),
    }
    return rows, trace


def endpoint_score(row: Mapping[str, Any]) -> tuple[float, float, float, str]:
    return (
        float(row["min_raw_delta"]),
        float(row["mean_raw_delta"]),
        float(row["primary_sum_delta"]),
        str(row["sequence"]),
    )




def stable_seed(protocol_id: str, parent_id: str) -> int:
    digest = hashlib.sha256(f"{protocol_id}|{parent_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") % (2**31 - 1)
    return value or 1

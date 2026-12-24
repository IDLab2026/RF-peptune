"""Four-objective profiles with an in-search balanced-improvement floor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from rf_peptune.final_v7.objectives import (
    OBJECTIVES,
    Calibration,
    FinalGoalProfile,
    FinalGoalSpec,
)


@dataclass(frozen=True)
class BalancedFourObjectiveProfile:
    """Keep all four properties in Pareto-MCTS and require joint progress.

    The earlier profile removed properties already at their screening target
    from the objective vector. This profile retains their non-inferiority
    floors while also rewarding further improvement. A raw-delta floor is an
    epsilon constraint, so candidates enter the feasible Pareto archive only
    after improving every property by the requested amount.
    """

    base: FinalGoalProfile
    minimum_raw_delta: float = 0.05
    delta_violation_scale: float = 0.05

    def __post_init__(self) -> None:
        if self.minimum_raw_delta < 0.0:
            raise ValueError("minimum_raw_delta must be non-negative")
        if self.delta_violation_scale <= 0.0:
            raise ValueError("delta_violation_scale must be positive")

    @classmethod
    def from_scores(
        cls,
        parent_scores: Mapping[str, float],
        specs: Sequence[FinalGoalSpec],
        calibration: Calibration,
        *,
        minimum_raw_delta: float = 0.05,
        delta_violation_scale: float = 0.05,
    ) -> "BalancedFourObjectiveProfile":
        return cls(
            FinalGoalProfile.from_scores(parent_scores, specs, calibration),
            minimum_raw_delta=minimum_raw_delta,
            delta_violation_scale=delta_violation_scale,
        )

    @property
    def parent_scores(self) -> Mapping[str, float]:
        return self.base.parent_scores

    @property
    def active_names(self) -> tuple[str, ...]:
        return OBJECTIVES

    @property
    def maintenance_names(self) -> tuple[str, ...]:
        return self.base.maintenance_names

    @property
    def objective_count(self) -> int:
        return len(OBJECTIVES)

    @property
    def reference_point(self) -> tuple[float, ...]:
        return tuple(-0.10 for _ in OBJECTIVES)

    @property
    def upper_point(self) -> tuple[float, ...]:
        return tuple(1.0 for _ in OBJECTIVES)

    def raw_deltas(self, scores: Mapping[str, float]) -> dict[str, float]:
        return {
            name: float(scores[name]) - float(self.parent_scores[name])
            for name in OBJECTIVES
        }

    def objective_vector(self, scores: Mapping[str, float]) -> tuple[float, ...]:
        raw = tuple(float(scores[name]) for name in OBJECTIVES)
        cdf = tuple(float(value) for value in self.base.calibration.transform(raw))
        return tuple(value - parent for value, parent in zip(cdf, self.base.parent_cdf))

    def magnitude_margins(self, scores: Mapping[str, float]) -> dict[str, float]:
        return {
            name: delta - self.minimum_raw_delta
            for name, delta in self.raw_deltas(scores).items()
        }

    def magnitude_violation(self, scores: Mapping[str, float]) -> float:
        return sum(
            max(0.0, -margin) / self.delta_violation_scale
            for margin in self.magnitude_margins(scores).values()
        )

    def property_maintenance_violation(self, scores: Mapping[str, float]) -> float:
        return self.base.constraint_violation(scores)

    def constraint_violation(self, scores: Mapping[str, float]) -> float:
        return self.property_maintenance_violation(scores) + self.magnitude_violation(scores)

    def feasible(self, scores: Mapping[str, float], tolerance: float = 1e-12) -> bool:
        return self.constraint_violation(scores) <= tolerance

    def target_count(self, scores: Mapping[str, float]) -> int:
        return self.base.target_count(scores)

    def annotate(self, scores: Mapping[str, float]) -> dict[str, object]:
        deltas = self.raw_deltas(scores)
        magnitude_violation = self.magnitude_violation(scores)
        maintenance_violation = self.property_maintenance_violation(scores)
        vector = self.objective_vector(scores)
        return {
            "active_goals": ";".join(OBJECTIVES),
            "maintenance_properties": ";".join(self.maintenance_names),
            "maintenance_pass": "yes" if maintenance_violation <= 1e-12 else "no",
            "magnitude_floor": self.minimum_raw_delta,
            "magnitude_pass": "yes" if magnitude_violation <= 1e-12 else "no",
            "property_constraint_violation": maintenance_violation,
            "magnitude_constraint_violation": magnitude_violation,
            "constraint_violation": maintenance_violation + magnitude_violation,
            "goal_target_count": self.target_count(scores),
            "cdf_objective_vector": list(vector),
            **{f"delta_{name}": value for name, value in deltas.items()},
            "min_raw_delta": min(deltas.values()),
            "mean_raw_delta": sum(deltas.values()) / len(deltas),
            **{
                f"constraint_margin_{name}": margin
                for name, margin in self.base.constraint_margins(scores).items()
            },
            **{
                f"magnitude_margin_{name}": margin
                for name, margin in self.magnitude_margins(scores).items()
            },
        }

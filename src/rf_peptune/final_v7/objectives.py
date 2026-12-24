"""Parent-adaptive objectives based on empirical-CDF improvements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


OBJECTIVES = ("permeability", "solubility", "nonfouling", "low_hemolysis")


class Calibration(Protocol):
    def transform(self, values: Sequence[float]) -> Sequence[float]: ...


@dataclass(frozen=True)
class FinalGoalSpec:
    name: str
    target: float
    maintenance_epsilon: float
    violation_scale: float

    def __post_init__(self) -> None:
        if self.maintenance_epsilon < 0:
            raise ValueError("maintenance_epsilon must be non-negative")
        if self.violation_scale <= 0:
            raise ValueError("violation_scale must be positive")


@dataclass(frozen=True)
class FinalGoalProfile:
    """Separate search coordinates from target-attainment reporting.

    Active objectives use empirical-CDF change relative to the parent. Targets
    determine which properties are active, but do not rescale or clip rewards.
    Properties already meeting their aspiration become non-inferiority
    constraints.
    """

    parent_scores: Mapping[str, float]
    parent_cdf: tuple[float, ...]
    specs: tuple[FinalGoalSpec, ...]
    active_names: tuple[str, ...]
    maintenance_names: tuple[str, ...]
    calibration: Calibration

    @classmethod
    def from_scores(
        cls,
        parent_scores: Mapping[str, float],
        specs: Sequence[FinalGoalSpec],
        calibration: Calibration,
    ) -> "FinalGoalProfile":
        specs = tuple(specs)
        if tuple(spec.name for spec in specs) != OBJECTIVES:
            raise ValueError(f"spec order must be {OBJECTIVES}")
        missing = [name for name in OBJECTIVES if name not in parent_scores]
        if missing:
            raise KeyError(f"missing parent scores: {', '.join(missing)}")
        raw = tuple(float(parent_scores[name]) for name in OBJECTIVES)
        parent_cdf = tuple(float(value) for value in calibration.transform(raw))
        active = tuple(
            spec.name for spec in specs
            if float(parent_scores[spec.name]) < spec.target
        )
        maintenance = tuple(spec.name for spec in specs if spec.name not in active)
        return cls(
            parent_scores=dict(parent_scores),
            parent_cdf=parent_cdf,
            specs=specs,
            active_names=active,
            maintenance_names=maintenance,
            calibration=calibration,
        )

    @property
    def objective_count(self) -> int:
        return max(1, len(self.active_names))

    @property
    def reference_point(self) -> tuple[float, ...]:
        return tuple(-0.10 for _ in range(self.objective_count))

    @property
    def upper_point(self) -> tuple[float, ...]:
        return tuple(1.0 for _ in range(self.objective_count))

    def objective_vector(self, scores: Mapping[str, float]) -> tuple[float, ...]:
        raw = tuple(float(scores[name]) for name in OBJECTIVES)
        cdf = tuple(float(value) for value in self.calibration.transform(raw))
        if not self.active_names:
            return (0.0,)
        index = {name: i for i, name in enumerate(OBJECTIVES)}
        return tuple(cdf[index[name]] - self.parent_cdf[index[name]] for name in self.active_names)

    def maintenance_floor(self, name: str) -> float:
        spec = self._spec(name)
        return max(spec.target, float(self.parent_scores[name]) - spec.maintenance_epsilon)

    def constraint_margins(self, scores: Mapping[str, float]) -> dict[str, float]:
        return {
            name: float(scores[name]) - self.maintenance_floor(name)
            for name in self.maintenance_names
        }

    def constraint_violation(self, scores: Mapping[str, float]) -> float:
        total = 0.0
        for name, margin in self.constraint_margins(scores).items():
            if margin < 0:
                total += -margin / self._spec(name).violation_scale
        return total

    def feasible(self, scores: Mapping[str, float], tolerance: float = 1e-12) -> bool:
        return self.constraint_violation(scores) <= tolerance

    def target_count(self, scores: Mapping[str, float]) -> int:
        return sum(float(scores[spec.name]) >= spec.target for spec in self.specs)

    def annotate(self, scores: Mapping[str, float]) -> dict[str, object]:
        vector = self.objective_vector(scores)
        return {
            "active_goals": ";".join(self.active_names),
            "maintenance_properties": ";".join(self.maintenance_names),
            "maintenance_pass": "yes" if self.feasible(scores) else "no",
            "constraint_violation": self.constraint_violation(scores),
            "goal_target_count": self.target_count(scores),
            "cdf_objective_vector": list(vector),
            **{
                f"constraint_margin_{name}": margin
                for name, margin in self.constraint_margins(scores).items()
            },
        }

    def _spec(self, name: str) -> FinalGoalSpec:
        for spec in self.specs:
            if spec.name == name:
                return spec
        raise KeyError(name)


def default_final_goal_specs() -> tuple[FinalGoalSpec, ...]:
    """Frozen screening aspirations; not experimental efficacy thresholds."""

    return (
        FinalGoalSpec("permeability", -6.0, 0.20, 0.30),
        FinalGoalSpec("solubility", 0.80, 0.05, 0.10),
        FinalGoalSpec("nonfouling", 0.50, 0.05, 0.10),
        FinalGoalSpec("low_hemolysis", 0.90, 0.03, 0.05),
    )

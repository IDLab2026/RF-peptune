"""Shared four-objective PepTune calibration and Pareto utilities."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Mapping, Sequence


OBJECTIVES = ("permeability", "solubility", "nonfouling", "low_hemolysis")
RAW_COLUMNS = {
    "permeability": "peptune_permeability_score",
    "solubility": "peptune_solubility_score",
    "nonfouling": "peptune_nonfouling_score",
    "low_hemolysis": "peptune_low_hemolysis_score",
}
DEFAULT_NONINFERIORITY = (-0.02, -0.03, -0.03, -0.01)


@dataclass(frozen=True)
class EmpiricalCalibration:
    """Frozen empirical CDF calibration for the four higher-is-better heads."""

    sorted_values: tuple[tuple[float, ...], ...]

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, str]]) -> "EmpiricalCalibration":
        values: list[list[float]] = [[] for _ in OBJECTIVES]
        for row in rows:
            for i, name in enumerate(OBJECTIVES):
                try:
                    values[i].append(float(row[RAW_COLUMNS[name]]))
                except (KeyError, TypeError, ValueError):
                    pass
        if any(not column for column in values):
            missing = [OBJECTIVES[i] for i, column in enumerate(values) if not column]
            raise ValueError(f"Calibration data missing objectives: {missing}")
        return cls(tuple(tuple(sorted(column)) for column in values))

    def transform(self, raw: Sequence[float]) -> tuple[float, float, float, float]:
        if len(raw) != len(OBJECTIVES):
            raise ValueError(f"Expected {len(OBJECTIVES)} objective values, got {len(raw)}")
        out: list[float] = []
        for value, reference in zip(raw, self.sorted_values):
            lo = bisect_left(reference, float(value))
            hi = bisect_right(reference, float(value))
            out.append((0.5 * (lo + hi)) / float(len(reference)))
        return tuple(out)  # type: ignore[return-value]


def raw_heads_from_row(row: Mapping[str, str]) -> tuple[float, float, float, float]:
    return tuple(float(row[RAW_COLUMNS[name]]) for name in OBJECTIVES)  # type: ignore[return-value]


def deltas(candidate: Sequence[float], reference: Sequence[float]) -> tuple[float, float, float, float]:
    return tuple(float(a) - float(b) for a, b in zip(candidate, reference))  # type: ignore[return-value]


def noninferiority_violation(
    delta: Sequence[float],
    tolerances: Sequence[float] = DEFAULT_NONINFERIORITY,
) -> float:
    return sum(max(0.0, float(floor) - float(value)) for value, floor in zip(delta, tolerances))


def is_noninferior(
    delta: Sequence[float],
    tolerances: Sequence[float] = DEFAULT_NONINFERIORITY,
) -> bool:
    return noninferiority_violation(delta, tolerances) <= 1e-12


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(float(x) >= float(y) - 1e-12 for x, y in zip(a, b)) and any(
        float(x) > float(y) + 1e-12 for x, y in zip(a, b)
    )


def pareto_indices(points: Sequence[Sequence[float]]) -> list[int]:
    return [
        i
        for i, point in enumerate(points)
        if not any(j != i and dominates(other, point) for j, other in enumerate(points))
    ]


def reference_directions() -> tuple[tuple[float, float, float, float], ...]:
    """Four singles, six pairs, four triples, and one balanced direction."""

    directions: list[tuple[float, float, float, float]] = []
    for size in (1, 2, 3):
        for active in combinations(range(4), size):
            weight = 1.0 / size
            directions.append(tuple(weight if i in active else 0.0 for i in range(4)))
    directions.append((0.25, 0.25, 0.25, 0.25))
    return tuple(directions)


def direction_utility(
    delta: Sequence[float],
    direction: Sequence[float],
    tolerances: Sequence[float] = DEFAULT_NONINFERIORITY,
) -> float:
    """Feasibility-first augmented Tchebycheff utility."""

    violation = noninferiority_violation(delta, tolerances)
    if violation > 0.0:
        return -1.0 - 10.0 * violation
    active = [float(value) for value, weight in zip(delta, direction) if float(weight) > 0.0]
    if not active:
        active = [float(value) for value in delta]
    return min(active) + 0.05 * sum(float(w) * float(v) for w, v in zip(direction, delta))

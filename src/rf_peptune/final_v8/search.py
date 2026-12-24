"""Risk-calibrated, root-local extensions for structure-feasible MCTS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rf_peptune.final_v7.search import (
    PredictedEvaluation,
    ReversibleSequenceEnvironment,
    SequenceParetoMCTS,
    SequenceSearchResult,
)


@dataclass(frozen=True)
class StructureRiskPolicy:
    """Convert calibrated mean action risk into a feasibility violation."""

    threshold: float = 0.47
    violation_scale: float = 0.10

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if self.violation_scale <= 0.0:
            raise ValueError("violation_scale must be positive")

    def violation(self, mean_action_risk: float) -> float:
        return max(0.0, float(mean_action_risk) - self.threshold) / self.violation_scale

    def eligible(self, mean_action_risk: float, tolerance: float = 1e-12) -> bool:
        return self.violation(mean_action_risk) <= tolerance


class RootLocalReversibleSequenceEnvironment(ReversibleSequenceEnvironment):
    """Restrict Round 2 to the union of local balls around validated roots."""

    def __init__(
        self,
        *,
        structural_roots: Sequence[str],
        max_root_distance: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.structural_roots = tuple(dict.fromkeys(structural_roots))
        self.max_root_distance = int(max_root_distance)
        if not self.structural_roots:
            raise ValueError("at least one structural root is required")
        if self.max_root_distance < 1:
            raise ValueError("max_root_distance must be at least one")
        for root in self.structural_roots:
            self._validate_state(root)
            if self.hamming(root) > self.max_hamming:
                raise ValueError("structural root exceeds parent Hamming limit")

    @staticmethod
    def distance(left: str, right: str) -> int:
        if len(left) != len(right):
            raise ValueError("sequence lengths differ")
        return sum(a != b for a, b in zip(left, right))

    def root_distance(self, state: str) -> int:
        self._validate_state(state)
        return min(self.distance(state, root) for root in self.structural_roots)

    def neighbors(self, state: str) -> list[str]:
        return [
            candidate for candidate in super().neighbors(state)
            if self.root_distance(candidate) <= self.max_root_distance
        ]


class StructureFeasibleSequenceParetoMCTS(SequenceParetoMCTS):
    """Feasible-archive MCTS with a small open-exploration probability."""

    def __init__(self, *, infeasible_exploration_rate: float = 0.10, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.infeasible_exploration_rate = float(infeasible_exploration_rate)
        if not 0.0 <= self.infeasible_exploration_rate <= 1.0:
            raise ValueError("infeasible_exploration_rate must be in [0, 1]")
        self._open_exploration_expansions = 0

    def _tree_step(self) -> Any | None:
        """Exclude exhausted roots before the base root-selection step."""

        available = {
            state: node for state, node in self.root.children.items()
            if self._has_capacity(node)
        }
        if not available:
            return None
        original = self.root.children
        self.root.children = available
        try:
            return super()._tree_step()
        finally:
            self.root.children = original

    def _select_expansion(
        self, states: Sequence[str]
    ) -> tuple[str, PredictedEvaluation]:
        predictions = [self.predict(state) for state in states]
        infeasible = [
            index for index, item in enumerate(predictions)
            if item.constraint_violation > 1e-12
        ]
        feasible = [
            index for index, item in enumerate(predictions)
            if item.constraint_violation <= 1e-12
        ]
        if feasible and infeasible and self.rng.random() < self.infeasible_exploration_rate:
            minimum = min(predictions[index].constraint_violation for index in infeasible)
            choices = [
                index for index in infeasible
                if predictions[index].constraint_violation <= minimum + 1e-9
            ]
            self.rng.shuffle(choices)
            index = max(
                choices,
                key=lambda item: (
                    self.hypervolume.gain(predictions[item].objectives, self.archive),
                    predictions[item].prior,
                ),
            )
            self._open_exploration_expansions += 1
            return states[index], predictions[index]
        return super()._select_expansion(states)

    def _select_child(self, parent: Any, children: Sequence[Any]) -> Any:
        feasible = [child for child in children if child.feasible_visits > 0]
        infeasible = [child for child in children if child.feasible_visits == 0]
        if feasible and infeasible and self.rng.random() < self.infeasible_exploration_rate:
            minimum = min(child.mean_violation() for child in infeasible)
            choices = [
                child for child in infeasible
                if child.mean_violation() <= minimum + 1e-9
            ]
            self.rng.shuffle(choices)
            return max(choices, key=lambda child: (child.prior, -child.visits))
        return super()._select_child(parent, children)

    def run(self, total_budget: int) -> SequenceSearchResult:
        result = super().run(total_budget)
        trace: Mapping[str, Any] = {
            **result.trace,
            "algorithm": "structure_feasible_root_local_pareto_mcts_v1p1",
            "infeasible_exploration_rate": self.infeasible_exploration_rate,
            "open_exploration_expansions": self._open_exploration_expansions,
        }
        return SequenceSearchResult(result.evaluations, result.pareto_front, trace)

"""Sequence-state constrained Pareto-MCTS with reversible transitions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


Vector = tuple[float, ...]


def _vector(values: Sequence[float], width: int | None = None) -> Vector:
    result = tuple(float(value) for value in values)
    if not result:
        raise ValueError("objective vector cannot be empty")
    if width is not None and len(result) != width:
        raise ValueError(f"expected {width} objectives, got {len(result)}")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"non-finite objective vector: {result}")
    return result


def dominates(left: Sequence[float], right: Sequence[float], tolerance: float = 1e-12) -> bool:
    a = _vector(left)
    b = _vector(right, len(a))
    return all(x >= y - tolerance for x, y in zip(a, b)) and any(
        x > y + tolerance for x, y in zip(a, b)
    )


def pareto_indices(points: Sequence[Sequence[float]]) -> list[int]:
    vectors = [_vector(point) for point in points]
    return [
        index
        for index, point in enumerate(vectors)
        if not any(
            other != index and dominates(candidate, point)
            for other, candidate in enumerate(vectors)
        )
    ]


def crowding_distances(points: Sequence[Sequence[float]]) -> list[float]:
    vectors = [_vector(point) for point in points]
    if not vectors:
        return []
    if len(vectors) <= 2:
        return [float("inf")] * len(vectors)
    width = len(vectors[0])
    distances = [0.0] * len(vectors)
    for objective in range(width):
        order = sorted(range(len(vectors)), key=lambda index: vectors[index][objective])
        lo = vectors[order[0]][objective]
        hi = vectors[order[-1]][objective]
        distances[order[0]] = float("inf")
        distances[order[-1]] = float("inf")
        if hi <= lo:
            continue
        for rank in range(1, len(order) - 1):
            index = order[rank]
            if not math.isinf(distances[index]):
                distances[index] += (
                    vectors[order[rank + 1]][objective]
                    - vectors[order[rank - 1]][objective]
                ) / (hi - lo)
    return distances


@dataclass(frozen=True)
class PredictedEvaluation:
    objectives: Vector
    constraint_violation: float
    prior: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "objectives", _vector(self.objectives))
        if self.constraint_violation < 0 or not math.isfinite(self.constraint_violation):
            raise ValueError("constraint_violation must be finite and non-negative")
        if not 0.0 <= self.prior <= 1.0:
            raise ValueError("prior must be in [0, 1]")


@dataclass(frozen=True)
class ConstrainedEvaluation:
    key: str
    state: str
    objectives: Vector
    constraint_violation: float
    payload: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "objectives", _vector(self.objectives))
        if self.constraint_violation < 0 or not math.isfinite(self.constraint_violation):
            raise ValueError("constraint_violation must be finite and non-negative")

    @property
    def feasible(self) -> bool:
        return self.constraint_violation <= 1e-12


class EpsilonParetoArchive:
    def __init__(
        self,
        objective_count: int,
        *,
        epsilon: float = 0.01,
        max_size: int = 256,
        quality_key: Callable[[ConstrainedEvaluation], tuple[Any, ...]] | None = None,
    ) -> None:
        self.objective_count = objective_count
        self.epsilon = float(epsilon)
        self.max_size = int(max_size)
        self.quality_key = quality_key or (lambda evaluation: (evaluation.key,))
        self._records: list[ConstrainedEvaluation] = []
        self.version = 0

    @property
    def records(self) -> tuple[ConstrainedEvaluation, ...]:
        return tuple(self._records)

    def _cell(self, vector: Sequence[float]) -> tuple[int, ...]:
        return tuple(math.floor(float(value) / self.epsilon) for value in vector)

    def add(self, evaluation: ConstrainedEvaluation) -> bool:
        if not evaluation.feasible:
            return False
        vector = _vector(evaluation.objectives, self.objective_count)
        if any(record.key == evaluation.key for record in self._records):
            return False
        if any(dominates(record.objectives, vector) for record in self._records):
            return False

        same_cell = [record for record in self._records if self._cell(record.objectives) == self._cell(vector)]
        if same_cell:
            best = max(same_cell, key=self.quality_key)
            if self.quality_key(evaluation) <= self.quality_key(best):
                return False
            self._records = [record for record in self._records if record not in same_cell]

        self._records = [
            record for record in self._records
            if not dominates(vector, record.objectives)
        ]
        self._records.append(evaluation)
        self._prune()
        self.version += 1
        return any(record.key == evaluation.key for record in self._records)

    def _prune(self) -> None:
        while len(self._records) > self.max_size:
            distances = crowding_distances([record.objectives for record in self._records])
            removable = [
                (distance, self.quality_key(self._records[index]), index)
                for index, distance in enumerate(distances)
                if not math.isinf(distance)
            ]
            index = min(removable)[2] if removable else min(
                range(len(self._records)), key=lambda i: self.quality_key(self._records[i])
            )
            self._records.pop(index)


def _van_der_corput(index: int, base: int) -> float:
    value = 0.0
    denominator = 1.0
    while index:
        index, remainder = divmod(index, base)
        denominator *= base
        value += remainder / denominator
    return value


class FixedReferenceHypervolume:
    """Deterministic fixed-reference hypervolume gain for online selection."""

    def __init__(
        self,
        reference: Sequence[float],
        upper: Sequence[float],
        *,
        samples: int = 512,
    ) -> None:
        self.reference = np.asarray(_vector(reference), dtype=float)
        self.upper = np.asarray(_vector(upper, len(self.reference)), dtype=float)
        if np.any(self.upper <= self.reference):
            raise ValueError("upper point must exceed reference in every objective")
        primes = (2, 3, 5, 7, 11, 13, 17, 19)
        if len(self.reference) > len(primes):
            raise ValueError("at most eight objectives are supported")
        unit = np.asarray([
            [_van_der_corput(index, primes[objective]) for objective in range(len(self.reference))]
            for index in range(1, samples + 1)
        ])
        self.points = self.reference + unit * (self.upper - self.reference)
        self._cached_version = -1
        self._covered = np.zeros(samples, dtype=bool)

    def gain(self, vector: Sequence[float], archive: EpsilonParetoArchive) -> float:
        if archive.version != self._cached_version:
            self._covered = np.zeros(len(self.points), dtype=bool)
            for record in archive.records:
                values = np.asarray(record.objectives, dtype=float)
                self._covered |= np.all(values >= self.points, axis=1)
            self._cached_version = archive.version
        values = np.asarray(_vector(vector, len(self.reference)), dtype=float)
        candidate = np.all(values >= self.points, axis=1)
        return float(np.count_nonzero(candidate & ~self._covered) / len(self.points))

    def fraction(self, records: Iterable[ConstrainedEvaluation]) -> float:
        covered = np.zeros(len(self.points), dtype=bool)
        for record in records:
            if record.feasible:
                covered |= np.all(np.asarray(record.objectives) >= self.points, axis=1)
        return float(np.count_nonzero(covered) / len(self.points))


class ReversibleSequenceEnvironment:
    def __init__(
        self,
        *,
        parent: str,
        mutable_positions: Sequence[int],
        alphabet: Iterable[str],
        max_hamming: int = 4,
    ) -> None:
        self.parent = parent
        self.mutable_positions = tuple(sorted(set(int(position) for position in mutable_positions)))
        self.alphabet = tuple(dict.fromkeys(str(residue) for residue in alphabet))
        self.max_hamming = int(max_hamming)
        if not self.parent:
            raise ValueError("parent cannot be empty")
        if any(position < 1 or position > len(parent) for position in self.mutable_positions):
            raise ValueError("mutable position outside parent sequence")

    def hamming(self, state: str) -> int:
        self._validate_state(state)
        return sum(left != right for left, right in zip(self.parent, state))

    def actions_from_parent(self, state: str) -> tuple[tuple[int, str], ...]:
        self._validate_state(state)
        return tuple(
            (index, residue)
            for index, (base, residue) in enumerate(zip(self.parent, state), start=1)
            if base != residue
        )

    def neighbors(self, state: str) -> list[str]:
        self._validate_state(state)
        neighbors: list[str] = []
        for position in self.mutable_positions:
            current = state[position - 1]
            choices = self.alphabet
            parent_residue = self.parent[position - 1]
            if parent_residue not in choices:
                choices = choices + (parent_residue,)
            for residue in choices:
                if residue == current:
                    continue
                chars = list(state)
                chars[position - 1] = residue
                candidate = "".join(chars)
                if self.hamming(candidate) <= self.max_hamming:
                    neighbors.append(candidate)
        return neighbors

    def operation(self, before: str, after: str) -> str:
        changed = [index for index, pair in enumerate(zip(before, after)) if pair[0] != pair[1]]
        if len(changed) != 1:
            raise ValueError("transition must change exactly one position")
        index = changed[0]
        if before[index] == self.parent[index]:
            return "add"
        if after[index] == self.parent[index]:
            return "revert"
        return "replace"

    def _validate_state(self, state: str) -> None:
        if len(state) != len(self.parent):
            raise ValueError("state length differs from parent")
        for index, (base, residue) in enumerate(zip(self.parent, state), start=1):
            if base != residue and index not in self.mutable_positions:
                raise ValueError(f"state mutates protected position {index}")


@dataclass
class _Node:
    state: str | None
    parent: _Node | None = None
    prior: float = 0.5
    own_evaluation: ConstrainedEvaluation | None = None
    children: dict[str, _Node] = field(default_factory=dict)
    visits: int = 0
    feasible_visits: int = 0
    objective_sum: list[float] = field(default_factory=list)
    violation_sum: float = 0.0

    @property
    def tree_depth(self) -> int:
        depth = 0
        cursor = self.parent
        while cursor is not None and cursor.state is not None:
            depth += 1
            cursor = cursor.parent
        return depth

    def mean_vector(self) -> Vector | None:
        if self.feasible_visits == 0:
            return None
        return tuple(value / self.feasible_visits for value in self.objective_sum)

    def mean_violation(self) -> float:
        return self.violation_sum / max(1, self.visits)


@dataclass(frozen=True)
class SequenceSearchResult:
    evaluations: tuple[ConstrainedEvaluation, ...]
    pareto_front: tuple[ConstrainedEvaluation, ...]
    trace: Mapping[str, Any]


class SequenceParetoMCTS:
    """Feasibility-first Pareto-MCTS over complete sequence states."""

    def __init__(
        self,
        *,
        environment: ReversibleSequenceEnvironment,
        objective_count: int,
        evaluate: Callable[[str], ConstrainedEvaluation],
        predict: Callable[[str], PredictedEvaluation],
        reference_point: Sequence[float],
        upper_point: Sequence[float],
        exploration: float = 0.25,
        widening_k: float = 1.5,
        widening_alpha: float = 0.5,
        max_tree_depth: int = 6,
        archive_size: int = 256,
        archive_epsilon: float = 0.01,
        hypervolume_samples: int = 512,
        quality_key: Callable[[ConstrainedEvaluation], tuple[Any, ...]] | None = None,
        seed: int = 0,
    ) -> None:
        self.environment = environment
        self.objective_count = int(objective_count)
        self.evaluate = evaluate
        self.predict = predict
        self.exploration = float(exploration)
        self.widening_k = float(widening_k)
        self.widening_alpha = float(widening_alpha)
        self.max_tree_depth = int(max_tree_depth)
        self.rng = random.Random(seed)
        self.root = _Node(None, objective_sum=[0.0] * objective_count)
        self.archive = EpsilonParetoArchive(
            objective_count,
            epsilon=archive_epsilon,
            max_size=archive_size,
            quality_key=quality_key,
        )
        self.hypervolume = FixedReferenceHypervolume(
            reference_point, upper_point, samples=hypervolume_samples
        )
        self._evaluated: dict[str, ConstrainedEvaluation] = {}
        self._counted: list[ConstrainedEvaluation] = []
        self._selection_events: list[dict[str, Any]] = []

    def add_reference(self, evaluation: ConstrainedEvaluation) -> None:
        self._validate_evaluation(evaluation)
        self._evaluated.setdefault(evaluation.state, evaluation)
        self.archive.add(evaluation)

    def add_known_state(
        self,
        evaluation: ConstrainedEvaluation,
        *,
        add_to_archive: bool = False,
    ) -> None:
        """Register an earlier-round score without spending the current budget."""

        self._validate_evaluation(evaluation)
        self._evaluated.setdefault(evaluation.state, evaluation)
        if add_to_archive:
            self.archive.add(evaluation)

    def add_root(self, evaluation: ConstrainedEvaluation) -> None:
        self._validate_evaluation(evaluation)
        if evaluation.state in self.root.children:
            return
        node = _Node(
            evaluation.state,
            parent=self.root,
            prior=1.0,
            own_evaluation=evaluation,
            objective_sum=[0.0] * self.objective_count,
        )
        self.root.children[evaluation.state] = node
        self._evaluated.setdefault(evaluation.state, evaluation)
        self._backpropagate(node, evaluation)
        self.archive.add(evaluation)

    def add_seed_child(
        self,
        parent_state: str,
        evaluation: ConstrainedEvaluation,
        *,
        count_budget: bool = True,
    ) -> None:
        parent = self._find_node(parent_state)
        if parent is None:
            raise KeyError(f"parent state is not a root: {parent_state}")
        self._validate_evaluation(evaluation)
        if evaluation.state in self._evaluated:
            return
        predicted = self.predict(evaluation.state)
        node = _Node(
            evaluation.state,
            parent=parent,
            prior=predicted.prior,
            own_evaluation=evaluation,
            objective_sum=[0.0] * self.objective_count,
        )
        parent.children[evaluation.state] = node
        self._evaluated[evaluation.state] = evaluation
        if count_budget:
            self._counted.append(evaluation)
        self._backpropagate(node, evaluation)
        self.archive.add(evaluation)

    def run(self, total_budget: int) -> SequenceSearchResult:
        if total_budget < len(self._counted):
            raise ValueError("total_budget is below seeded evaluation count")
        while len(self._counted) < total_budget:
            node = self._tree_step()
            if node is None:
                break
        return SequenceSearchResult(
            evaluations=tuple(self._counted),
            pareto_front=self.archive.records,
            trace={
                "algorithm": "sequence_state_feasibility_first_global_hv_pareto_mcts",
                "budget_requested": total_budget,
                "evaluations": len(self._counted),
                "unique_states": len(self._evaluated),
                "archive_size": len(self.archive.records),
                "hypervolume_fraction": self.hypervolume.fraction(self.archive.records),
                "selection_events": self._selection_events,
            },
        )

    def _tree_step(self) -> _Node | None:
        if not self.root.children:
            return None
        node = self._select_child(self.root, list(self.root.children.values()))
        while node.state is not None:
            candidates = self._candidate_states(node)
            limit = max(
                1,
                int(math.ceil(self.widening_k * max(1, node.visits) ** self.widening_alpha)),
            )
            if candidates and len(node.children) < limit and node.tree_depth < self.max_tree_depth:
                state, predicted = self._select_expansion(candidates)
                child = _Node(
                    state,
                    parent=node,
                    prior=predicted.prior,
                    objective_sum=[0.0] * self.objective_count,
                )
                node.children[state] = child
                evaluation = self.evaluate(state)
                self._validate_evaluation(evaluation)
                if state in self._evaluated:
                    node.children.pop(state, None)
                    return None
                child.own_evaluation = evaluation
                self._evaluated[state] = evaluation
                self._counted.append(evaluation)
                self._backpropagate(child, evaluation)
                self.archive.add(evaluation)
                self._selection_events.append({
                    "mode": "expand",
                    "parent": node.state,
                    "state": state,
                    "operation": self.environment.operation(node.state, state),
                    "predicted_violation": predicted.constraint_violation,
                    "feasible": evaluation.feasible,
                })
                return child

            children = [child for child in node.children.values() if self._has_capacity(child)]
            if not children:
                if candidates and node.tree_depth < self.max_tree_depth:
                    state, predicted = self._select_expansion(candidates)
                    child = _Node(
                        state,
                        parent=node,
                        prior=predicted.prior,
                        objective_sum=[0.0] * self.objective_count,
                    )
                    node.children[state] = child
                    evaluation = self.evaluate(state)
                    self._validate_evaluation(evaluation)
                    child.own_evaluation = evaluation
                    self._evaluated[state] = evaluation
                    self._counted.append(evaluation)
                    self._backpropagate(child, evaluation)
                    self.archive.add(evaluation)
                    return child
                return None
            node = self._select_child(node, children)
        return None

    def _candidate_states(self, node: _Node) -> list[str]:
        if node.state is None or node.tree_depth >= self.max_tree_depth:
            return []
        return [
            state for state in self.environment.neighbors(node.state)
            if state not in self._evaluated and state not in node.children
        ]

    def _has_capacity(self, node: _Node) -> bool:
        if node.state is None or node.tree_depth >= self.max_tree_depth:
            return False
        if self._candidate_states(node):
            return True
        return any(self._has_capacity(child) for child in node.children.values())

    def _select_expansion(self, states: Sequence[str]) -> tuple[str, PredictedEvaluation]:
        predictions = [self.predict(state) for state in states]
        feasible = [index for index, item in enumerate(predictions) if item.constraint_violation <= 1e-12]
        if not feasible:
            minimum = min(item.constraint_violation for item in predictions)
            choices = [
                index for index, item in enumerate(predictions)
                if item.constraint_violation <= minimum + 1e-9
            ]
            self.rng.shuffle(choices)
            index = max(choices, key=lambda i: predictions[i].prior)
            return states[index], predictions[index]

        points = [predictions[index].objectives for index in feasible]
        front_local = pareto_indices(points)
        front = [feasible[index] for index in front_local]
        crowding = crowding_distances([predictions[index].objectives for index in front])
        choices = list(zip(front, crowding))
        self.rng.shuffle(choices)
        index, _ = max(
            choices,
            key=lambda item: (
                self.hypervolume.gain(predictions[item[0]].objectives, self.archive),
                math.isinf(item[1]),
                item[1],
                predictions[item[0]].prior,
            ),
        )
        return states[index], predictions[index]

    def _select_child(self, parent: _Node, children: Sequence[_Node]) -> _Node:
        rows: list[tuple[_Node, Vector, float, float]] = []
        for child in children:
            mean = child.mean_vector()
            predicted = self.predict(child.state) if child.state is not None else None
            base = mean if mean is not None else predicted.objectives  # type: ignore[union-attr]
            violation = (
                child.mean_violation()
                if child.visits else predicted.constraint_violation  # type: ignore[union-attr]
            )
            bonus = self.exploration * (0.25 + 0.75 * child.prior) * math.sqrt(
                math.log(max(2, parent.visits + 1)) / max(1, child.visits)
            )
            rows.append((child, tuple(value + bonus for value in base), violation, bonus))

        feasible = [index for index, row in enumerate(rows) if row[0].feasible_visits > 0]
        if not feasible:
            minimum = min(row[2] for row in rows)
            choices = [index for index, row in enumerate(rows) if row[2] <= minimum + 1e-9]
            self.rng.shuffle(choices)
            index = max(
                choices,
                key=lambda candidate: (
                    rows[candidate][0].prior,
                    -rows[candidate][0].visits,
                ),
            )
            return rows[index][0]

        front_local = pareto_indices([rows[index][1] for index in feasible])
        front = [feasible[index] for index in front_local]
        crowding = crowding_distances([rows[index][1] for index in front])
        choices = list(zip(front, crowding))
        self.rng.shuffle(choices)
        index, _ = max(
            choices,
            key=lambda item: (
                self.hypervolume.gain(rows[item[0]][1], self.archive),
                math.isinf(item[1]),
                item[1],
                rows[item[0]][3],
                -rows[item[0]][0].visits,
                rows[item[0]][0].prior,
            ),
        )
        return rows[index][0]

    def _backpropagate(self, node: _Node, evaluation: ConstrainedEvaluation) -> None:
        cursor: _Node | None = node
        while cursor is not None:
            cursor.visits += 1
            cursor.violation_sum += evaluation.constraint_violation
            if evaluation.feasible:
                cursor.feasible_visits += 1
                for index, value in enumerate(evaluation.objectives):
                    cursor.objective_sum[index] += value
            cursor = cursor.parent

    def _find_node(self, state: str) -> _Node | None:
        return self.root.children.get(state)

    def _validate_evaluation(self, evaluation: ConstrainedEvaluation) -> None:
        _vector(evaluation.objectives, self.objective_count)
        if evaluation.key != evaluation.state:
            raise ValueError("evaluation key must equal sequence state")

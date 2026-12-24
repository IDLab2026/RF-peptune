"""Deterministic endpoint selection from a frozen trajectory."""

from .search import endpoint_score


def mutation_ids(parent, candidate):
    if len(parent) != len(candidate):
        raise ValueError("Sequence length changed in substitution-only search")
    return tuple(f"{left}{position}{right}" for position, (left, right)
                 in enumerate(zip(parent, candidate), 1) if left != right)

def eligible(rows):
    return [row for row in rows if int(row["depth"]) >= 2]

def feasible(rows):
    return [row for row in eligible(rows) if row["relative_tradeoff_feasible"] == "yes"]

def permeability_directed(pool):
    heads = ("delta_solubility", "delta_nonfouling", "delta_low_hemolysis")
    strict = [row for row in pool if all(float(row[head]) >= 0 for head in heads)]
    loose = [row for row in pool if all(float(row[head]) >= -.01 for head in heads)]
    choices = strict or loose
    if choices:
        best = min(choices, key=lambda row: (-float(row["delta_permeability"]), row["entry_id"]))
        return {**best, "selection_set": "F" if strict else "Fprime",
                "endpoint_rule": "Perm-directed permeability maximum with lexicographically smallest entry_id for ties"}
    return {}


def chebyshev(rows):
    return max(eligible(rows), key=endpoint_score, default={})

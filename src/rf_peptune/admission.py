"""Two-stage AF-Multimer admission and property-blind compatibility graphs."""

from collections import defaultdict
from itertools import combinations


ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
TRIAGE = (65, 10.6, 2.5, -7.5, 1.5, 0.75)
ROBUST = (70, 9.6, 2.0, -5, 1.0, 0.5)
MODES = ("ungated", "W1_only", "W1_W2_pair_complete", "absolute_only")


def make_single_panel(parents):
    output = []
    for parent in parents:
        pid, seq = parent["entry_id"], parent["sequence"]
        sites = sorted(int(site) for site in parent["mutable_positions"].split(","))
        if len(set(sites)) != 6 or len(sites) != 6 or sites[0] < 1 or sites[-1] > len(seq):
            raise ValueError(f"{pid}: expected six distinct one-based positions")
        common = {
            "seed_entry_id": pid, "seed_sequence": seq, "target": parent["target"],
            "backbone_pdb": parent.get("backbone_pdb", ""),
        }
        output.append({**common, "entry_id": f"{pid}__WT", "sequence": seq, "pair_role": "parent"})
        for position in sites:
            for residue in ALPHABET:
                native = seq[position - 1]
                if residue == native:
                    continue
                action = f"{native}{position}{residue}"
                output.append({
                    **common, "entry_id": f"{pid}__{action}", "pair_role": "candidate",
                    "sequence": seq[:position - 1] + residue + seq[position:],
                    "action_id": action, "action_position": position,
                    "parent_residue": native, "mutant_residue": residue,
                })
    return output


def make_pair_panel(parents, w1):
    by_parent = defaultdict(list)
    for row in w1:
        if row["dual_model_action_whitelist_pass"] == "yes":
            by_parent[row["seed_entry_id"]].append(row)
    output = []
    for parent in parents:
        pid, seq = parent["entry_id"], parent["sequence"]
        singles = sorted(by_parent[pid], key=lambda row: (int(row["action_position"]), row["mutant_residue"]))
        common = {
            "seed_entry_id": pid, "seed_sequence": seq, "target": parent["target"],
            "backbone_pdb": parent.get("backbone_pdb", ""),
        }
        pairs = []
        for left, right in combinations(singles, 2):
            first, second = int(left["action_position"]), int(right["action_position"])
            if first == second:
                continue
            a, b = left["action_id"], right["action_id"]
            chars = list(seq)
            chars[first - 1], chars[second - 1] = left["mutant_residue"], right["mutant_residue"]
            pairs.append({
                **common, "entry_id": f"{pid}__pair__{a}__{b}", "pair_role": "candidate",
                "sequence": "".join(chars), "pair_action_1": a, "pair_action_2": b,
            })
        if pairs:
            output.append({**common, "entry_id": f"{pid}__pair_WT", "sequence": seq, "pair_role": "parent"})
            output.extend(pairs)
    return output


def dual_gate(first, second, full_key):
    other = {row["entry_id"]: row for row in second}
    if {row["entry_id"] for row in first} != other.keys() or len(first) != len(other) or len(second) != len(other):
        raise ValueError("The two AF-Multimer model panels disagree")
    output = []
    for row in first:
        pair = (row, other[row["entry_id"]])
        absolute = all(r["absolute_gate_pass"] == "yes" for r in pair)
        relative = all(r["paired_gate_pass"] == "yes" for r in pair)
        reason = "passed" if absolute and relative else (
            "relative_only" if absolute else "absolute_only" if relative else "joint")
        output.append({
            **row, "dual_absolute_pass": "yes" if absolute else "no",
            full_key: "yes" if absolute and relative else "no",
            "rejection_reason": reason,
        })
    return output


def graphs(parents, action_panel, w1, w2):
    all_nodes, relative_nodes, absolute_nodes = (defaultdict(set) for _ in range(3))
    relative_edges, absolute_edges = defaultdict(set), defaultdict(set)
    for row in action_panel:
        if row.get("action_id"):
            all_nodes[row["seed_entry_id"]].add(row["action_id"])
    for row in w1:
        pid, node = row["seed_entry_id"], row["action_id"]
        if node not in all_nodes[pid]:
            raise ValueError(f"{pid}: unrecognized rescreened action {node}")
        if row["dual_model_action_whitelist_pass"] == "yes":
            relative_nodes[pid].add(node)
        if row["dual_absolute_pass"] == "yes":
            absolute_nodes[pid].add(node)
    for row in w2:
        pid = row["seed_entry_id"]
        edge = tuple(sorted((row["pair_action_1"], row["pair_action_2"])))
        if edge[0][1:-1] == edge[1][1:-1] or not set(edge) <= relative_nodes[pid]:
            raise ValueError(f"{pid}: rescreened pairs must come from distinct relative-W1 sites")
        if row["dual_model_pair_whitelist_pass"] == "yes":
            relative_edges[pid].add(edge)
        if row["dual_absolute_pass"] == "yes":
            if not set(edge) <= absolute_nodes[pid]:
                raise ValueError(f"{pid}: absolute edge lacks dual-absolute singleton support")
            absolute_edges[pid].add(edge)
    result = {mode: [] for mode in MODES}
    for parent in parents:
        pid = parent["entry_id"]
        for mode, nodes, edges in (
            (MODES[0], all_nodes[pid], None),
            (MODES[1], relative_nodes[pid], None),
            (MODES[2], relative_nodes[pid], relative_edges[pid]),
            (MODES[3], absolute_nodes[pid], absolute_edges[pid]),
        ):
            result[mode].append({
                "parent_id": pid, "admission_mode": mode, "allowed_action_ids": sorted(nodes),
                "pair_rule": "all_cross_position" if edges is None else "explicit_pair_complete",
                "allowed_pairs": sorted(edges or ()),
            })
    return result

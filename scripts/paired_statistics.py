"""Recompute paired benchmark statistics from the paper's processed CSV tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from rf_peptune.statistics import (
    bootstrap, exact_mcnemar, heterogeneity_wald, holm_bonferroni, probability_of_superiority,
)

RMSD = "boltz2_registered_rmsd_A"
ARMS = ("ungated", "w1_only", "pair_complete", "absolute_only", "perm_directed")
QC = "pair_and_parent_geometry_qc_pass"


def truth(series):
    return series.astype(str).str.lower().isin(("yes", "true", "1", "1.0"))


def arm_outcomes(frame, cutoff):
    geometry = truth(frame[QC]) & truth(frame.boltz2_closed_le_1p5A) & frame[RMSD].lt(cutoff)
    p4 = truth(frame.all4_positive)
    return {"G": geometry, "P4": p4, "J": geometry & p4, "G_perm": geometry & frame.delta_perm.gt(0)}


def comparison(reference, comparator, outcome):
    return {
        "outcome": outcome, "reference_n_success": int(reference.sum()),
        "comparator_n_success": int(comparator.sum()),
        **bootstrap(100 * (comparator.astype(float) - reference.astype(float))),
        **exact_mcnemar(reference, comparator),
    }


def arm_tables(frame, arm1, arm2, matched=False, cutoff=3):
    left = frame[frame.arm.eq(arm1)].set_index("parent_id").sort_index()
    right = frame[frame.arm.eq(arm2)].set_index("parent_id").sort_index()
    if not left.index.equals(right.index):
        raise ValueError("The endpoint table must include a row per parent and arm, including missing endpoints")
    if matched:
        keep = truth(left.endpoint_available) & truth(right.endpoint_available) & truth(left[QC]) & truth(right[QC])
        left, right = left.loc[keep], right.loc[keep]
    a, b = arm_outcomes(left, cutoff), arm_outcomes(right, cutoff)
    return [comparison(a[key], b[key], key) for key in a]


def analyze_endpoints(frame):
    if frame.duplicated(["parent_id", "arm"]).any() or set(frame.arm) != set(ARMS):
        raise ValueError("Expected unique parent/arm rows for all five manuscript arms")
    output = {}
    for key, subset in [("All", frame), *list(frame.groupby("target", sort=True))]:
        output[key] = {
            "W1_only_vs_Ungated_all_input": arm_tables(subset, "ungated", "w1_only"),
            "Pair_vs_W1_only_all_input": arm_tables(subset, "w1_only", "pair_complete"),
            "Pair_vs_W1_only_matched": arm_tables(subset, "w1_only", "pair_complete", matched=True),
            "Pair_vs_W1_only_all_input_2A": arm_tables(subset, "w1_only", "pair_complete", cutoff=2),
            "Perm_directed_vs_W1_only_all_input": arm_tables(subset, "w1_only", "perm_directed"),
        }
        matched = output[key]["Pair_vs_W1_only_matched"]
        for row, p in zip(matched, holm_bonferroni([row["p_mcnemar"] for row in matched])):
            row["p_holm"] = p
    wide = frame.set_index(["parent_id", "arm"]).unstack("arm").sort_index()
    w, p = wide[RMSD]["w1_only"], wide[RMSD]["pair_complete"]
    matched = w.notna() & p.notna()
    w, p = w[matched], p[matched]
    wins, losses = int(p.lt(w).sum()), int(p.gt(w).sum())
    output["paired_registered_RMSD"] = {
        **bootstrap(p.lt(w), null=.5), "wins": wins, "losses": losses, "ties": len(w) - wins - losses,
        "p_sign_nontied": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
    }
    pair = frame.loc[frame.arm.eq("pair_complete")].set_index("parent_id")
    absolute = frame.loc[frame.arm.eq("absolute_only")].set_index("parent_id").reindex(pair.index)
    valid = pair[RMSD].notna() & absolute[RMSD].notna()
    pair, absolute = pair.loc[valid], absolute.loc[valid]
    a, b = arm_outcomes(pair, 3), arm_outcomes(absolute, 3)
    supplemental = [comparison(a[key], b[key], key) for key in a]
    for field in (RMSD, "mean_raw_delta"):
        supplemental.append({"outcome": field, **bootstrap(absolute[field] - pair[field])})
    raw = [row.get("p_mcnemar", row.get("p_raw")) for row in supplemental]
    if all(p is not None for p in raw):
        for row, adjusted in zip(supplemental, holm_bonferroni(raw)):
            row["p_holm"] = adjusted
    output["absolute_admission_exploratory"] = supplemental
    w1 = frame.loc[frame.arm.eq("w1_only")].set_index("parent_id").reindex(absolute.index)
    output["absolute_vs_w1_matched"] = {
        "mean_raw_delta": bootstrap(absolute.mean_raw_delta - w1.mean_raw_delta),
        "drift_risk_pp": bootstrap(100 * (absolute[RMSD].gt(3).astype(float) - w1[RMSD].gt(3).astype(float))),
    }
    return output


def analyze_pairs(frame):
    data = frame[truth(frame[QC]) & frame[RMSD].notna()]
    result = {}
    for question, question_rows in data.groupby("question", sort=True):
        rows = []
        for (pid, target), group in question_rows.groupby(["parent_id", "target"], sort=True):
            rejected = group.loc[group.arm.eq("both_models_fail"), RMSD]
            admitted = group.loc[group.arm.eq("both_models_pass"), RMSD]
            if len(rejected) and len(admitted):
                rows.append((pid, target, probability_of_superiority(rejected, admitted)))
        parent_pos = pd.DataFrame(rows, columns=["parent_id", "target", "pos"])
        by_target = {target: bootstrap(g.pos, .5) for target, g in parent_pos.groupby("target", sort=True)}
        estimates = parent_pos.groupby("target").pos.mean()
        variances = parent_pos.groupby("target").pos.var() / parent_pos.groupby("target").pos.count()
        wald = (heterogeneity_wald(estimates, variances)
                if len(estimates) == 3 and np.isfinite(variances).all() and variances.gt(0).all() else None)
        result[question] = {
            "all": bootstrap(parent_pos.pos, .5), "by_target": by_target,
            "heterogeneity": wald, "n_quality_controlled_pairs": len(question_rows),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", type=Path, required=True)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {"endpoint_comparisons": analyze_endpoints(pd.read_csv(args.endpoints))}
    if args.pairs:
        data["double_mutant_comparisons"] = analyze_pairs(pd.read_csv(args.pairs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Redraw final-manuscript quantitative panels from the processed benchmark."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paired_statistics import ARMS, QC, RMSD, analyze_endpoints, analyze_pairs, arm_outcomes, truth
from rf_peptune.statistics import bootstrap

LABELS = dict(zip(ARMS, ("Ungated", "W1-only", "Pair", "Abs-pair", "Perm-directed")))
COLORS = dict(zip(ARMS, ("#B64342", "#0F4D92", "#42949E", "#C97E24", "#147D6A")))
OUTCOMES = {"G": "Pose retention", "P4": "All four improve", "G_perm": "Pose and permeability", "J": "Joint success"}


def wilson(successes, total):
    p = np.asarray(successes) / total
    z2 = 1.959963984540054 ** 2
    mid = (p + z2 / (2 * total)) / (1 + z2 / total)
    err = np.sqrt(p * (1 - p) * z2 / total + z2 ** 2 / (4 * total ** 2)) / (1 + z2 / total)
    return mid - err, mid + err


def effect(ax, rows, names, xlabel, scale=1):
    for y, (row, name) in enumerate(zip(rows, names)):
        x, lo, hi = (scale * row[key] for key in ("estimate", "ci_low", "ci_high"))
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt="o", color="#15496E", capsize=3)
    ax.axvline(0, color="0.6", linewidth=1)
    ax.set(yticks=range(len(names)), yticklabels=names, xlabel=xlabel)
    ax.invert_yaxis()


def pose_panels(frame):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    targets = ("All", "MCL1", "MDM2", "GABARAP")
    for index, arm in enumerate(ARMS[:2]):
        subset = frame[frame.arm.eq(arm)]
        groups = [subset, *(subset[subset.target.eq(target)] for target in targets[1:])]
        n = np.array([len(group) for group in groups])
        k = np.array([int(arm_outcomes(group, 3)["G"].sum()) for group in groups])
        p = k / n
        lo, hi = wilson(k, n)
        a.bar(np.arange(4) + (index - .5) * .35, 100*p, width=.35,
              yerr=[100*(p-lo), 100*(hi-p)], capsize=2, color=COLORS[arm], label=LABELS[arm])
        cutoffs = np.linspace(.5, 5, 181)
        k = np.array([arm_outcomes(subset, value)["G"].sum() for value in cutoffs])
        lo, hi = wilson(k, len(subset))
        b.plot(cutoffs, 100*k / len(subset), color=COLORS[arm], label=LABELS[arm])
        b.fill_between(cutoffs, 100*lo, 100*hi, color=COLORS[arm], alpha=.15)
    a.set(xticks=range(4), xticklabels=targets, ylabel="Pose retention (%)", ylim=(0, 100))
    b.set(xlabel="Registered Cα RMSD cutoff (Å)", ylabel="Pose retention (%)", ylim=(0, 100))
    for axis in (a, b):
        axis.legend(frameon=False)
    return fig


def double_mutant_panels(frame, pairs, reach):
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    valid = pairs[truth(pairs[QC]) & pairs[RMSD].notna()]
    primary = valid[valid.question.eq("ExpB")]
    strata = (primary[primary.ca_dist_A.lt(8)], primary[primary.ca_dist_A.ge(8) & primary.ca_dist_A.lt(12)],
              primary[primary.ca_dist_A.ge(12)], valid[valid.question.eq("Q2")])
    for index, subset in enumerate(strata):
        for shift, label, color in ((-.15, "both_models_pass", "#0F4D92"), (.15, "both_models_fail", "#B64342")):
            values = subset.loc[subset.arm.eq(label), RMSD].clip(lower=1e-3)
            violin = a.violinplot(np.log10(values), positions=[index + shift], widths=.28, showmedians=True)
            for patch in violin["bodies"]:
                patch.set_facecolor(color)
    a.set(xticks=range(4), xticklabels=["<8 Å", "8–12 Å", "≥12 Å", "Distal"], ylabel="log₁₀ registered RMSD (Å)")
    stats = analyze_pairs(pairs)
    records = [stats["ExpB"]["all"], *(stats["ExpB"]["by_target"][t] for t in ("MCL1", "MDM2", "GABARAP")),
               stats["Q2"]["all"]]
    effect(b, [{key: row[key] - .5 for key in ("estimate", "ci_low", "ci_high")} for row in records],
           ["All", "MCL1", "MDM2", "GABARAP", "Distal"], "Probability of superiority − 0.50")
    for mode in ARMS[:3]:
        values = reach[reach.regime.eq(mode)][[f"n_depth_{i}" for i in range(1, 5)]]
        q1, med, q3 = (values.quantile(q).to_numpy().clip(min=1) for q in (.25, .5, .75))
        c.plot(range(1, 5), med, "o-", label=LABELS[mode], color=COLORS[mode])
        c.fill_between(range(1, 5), q1, q3, color=COLORS[mode], alpha=.15)
    c.set(xlabel="Hamming depth", ylabel="Reachable sequences", yscale="log", xticks=range(1, 5))
    c.legend(frameon=False)
    pools = frame[truth(frame.endpoint_available)].pivot(index="parent_id", columns="arm", values="pool_n_feasible")
    left, right = pools["w1_only"], pools["pair_complete"]
    d.scatter(left, right, s=8, alpha=.45, color=COLORS["pair_complete"])
    limit = max(left.max(), right.max())
    d.plot([0, limit], [0, limit], color="0.5", linewidth=1)
    d.set(xlabel="W1-only feasible-pool size", ylabel="Pair feasible-pool size")
    d.text(.04, .93, "W2: 73.9% pass, 26.1% rejected", transform=d.transAxes)
    return fig


def paired_outputs(frame, first, second):
    selected = frame[truth(frame.endpoint_available) & truth(frame[QC]) & frame.arm.isin((first, second))]
    left = selected[selected.arm.eq(first)].set_index("parent_id")
    right = selected[selected.arm.eq(second)].set_index("parent_id")
    common = left.index.intersection(right.index).sort_values()
    return left.loc[common], right.loc[common]


def pair_comparison(frame):
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
    left, right = paired_outputs(frame, "w1_only", "pair_complete")
    low, high = min(left[RMSD].min(), right[RMSD].min()), max(left[RMSD].max(), right[RMSD].max())
    a.scatter(left[RMSD], right[RMSD], s=8, alpha=.45, color=COLORS["pair_complete"])
    a.plot([low, high], [low, high], color="0.5", linewidth=1)
    a.axhline(3, color="0.6", linestyle=":")
    a.axvline(3, color="0.6", linestyle=":")
    a.set(xscale="log", yscale="log", xlabel="W1-only registered RMSD (Å)", ylabel="Pair registered RMSD (Å)")
    stats = analyze_endpoints(frame)["All"]["Pair_vs_W1_only_matched"]
    first, second = arm_outcomes(left, 3)["J"], arm_outcomes(right, 3)["J"]
    delta = 100 * (second.astype(float) - first.astype(float))
    cap = left.n_scored_states.eq(256) & right.n_scored_states.eq(256)
    bins = [bootstrap(delta[cap]), bootstrap(delta[~cap])]
    names = [OUTCOMES[row["outcome"]] for row in stats] + ["Both arms reach cap", "Other pairs"]
    effect(b, stats + bins, names, "Pair minus W1-only (pp)")
    flows = [int((first & second).sum()), int((~first & second).sum()),
             int((first & ~second).sum()), int((~first & ~second).sum())]
    c.barh(["Success in both", "Gains", "Losses", "Failure in both"], flows, color="#42949E")
    c.invert_yaxis()
    c.set_xlabel("Matched parents")
    workload = frame.groupby("arm").n_scored_states.sum()
    d.bar(["W1-only", "Pair"], [workload["w1_only"], workload["pair_complete"]],
          color=[COLORS["w1_only"], COLORS["pair_complete"]])
    d.set_ylabel("Unique property-scored states")
    d.text(.04, .93, "3D candidates: 56,316 vs 368,026", transform=d.transAxes)
    return fig


def permeability(frame):
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    labels = ["Permeability", "Solubility", "Nonfouling", "Low hemolysis"]
    columns = ["delta_perm", "delta_sol", "delta_nf", "delta_low_hem"]
    for i, arm in enumerate(ARMS[:4]):
        sample = frame[frame.arm.eq(arm) & truth(frame.endpoint_available)]
        freq = 100 * sample[columns].idxmin(axis=1).value_counts(normalize=True).reindex(columns, fill_value=0)
        a.bar(np.arange(4) + (i - 1.5) * .18, freq, width=.18, color=COLORS[arm], label=LABELS[arm])
    a.set(xticks=range(4), xticklabels=labels, ylabel="Chebyshev bottleneck (%)")
    a.legend(frameon=False, fontsize=8)
    left, right = paired_outputs(frame, "w1_only", "perm_directed")
    b.scatter(left.delta_perm, right.delta_perm, s=8, color=COLORS["perm_directed"], alpha=.4)
    lo = min(left.delta_perm.min(), right.delta_perm.min())
    hi = max(left.delta_perm.max(), right.delta_perm.max())
    b.plot([lo, hi], [lo, hi], color="0.5", linewidth=1)
    b.set(xlabel="W1-only Δ permeability", ylabel="Perm-directed Δ permeability")
    labels = ["Matched pose", "Matched joint", "All-input pose", "All-input joint"]
    for i, (arm, matched) in enumerate(zip(("w1_only", "perm_directed"), (left, right))):
        all_input = frame[frame.arm.eq(arm)]
        k = [int(arm_outcomes(data, 3)[key].sum()) for data in (matched, all_input) for key in ("G", "J")]
        n = [len(matched)]*2 + [len(all_input)]*2
        p = np.array(k) / n
        lo, hi = wilson(k, np.array(n))
        c.bar(np.arange(4)+(i-.5)*.34, 100*p, width=.34, color=COLORS[arm], label=LABELS[arm],
              yerr=[100*(p-lo), 100*(hi-p)], capsize=2)
    c.set(xticks=range(4), xticklabels=labels, ylabel="Yield (%)", ylim=(0, 100))
    c.tick_params(axis="x", labelrotation=14)
    c.legend(frameon=False, fontsize=8)
    d.scatter(right.delta_perm-left.delta_perm, right.delta_tpsa_A2-left.delta_tpsa_A2,
              s=8, color=COLORS["perm_directed"], alpha=.4)
    d.axhline(0, color="0.6")
    d.axvline(0, color="0.6")
    d.set(xlabel="Paired Δ permeability", ylabel="Paired ΔTPSA (Å²)")
    return fig


def absolute_admission(frame, gate_data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    gates = pd.DataFrame(gate_data["gate_breakdown"])
    rejected = gates.loc[gates.reason.ne("passed")].groupby(["level","reason"]).n_tested.sum().unstack()
    fractions = 100 * rejected.div(rejected.sum(axis=1), axis=0)
    fractions.rename(columns={"relative_only": "Relative only", "absolute_only": "Absolute only", "joint": "Both"}).plot(
        kind="bar", stacked=True, ax=a, color=["#C97E24", "#9CA3AF", "#0F4D92"])
    a.set(xlabel="Screening level", ylabel="Logged rejections (%)")
    a.legend(frameon=False, fontsize=8)
    rows = [r for r in analyze_endpoints(frame)["absolute_admission_exploratory"] if r["outcome"] in OUTCOMES]
    effect(b, rows, [OUTCOMES[r["outcome"]] for r in rows], "Abs-pair minus Pair (pp)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    folder = args.source_data
    frame = pd.read_csv(folder / "01_endpoints_all_arms.csv")
    pairs = pd.read_csv(folder / "04_fig3_rejection_pairs.csv")
    reach = pd.read_csv(folder / "05_fig4d_reachability.csv")
    gates = json.loads((folder / "05_fig4d_gate_breakdown.json").read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures = (
        ("Fig2_pose", pose_panels, (frame,)),
        ("Fig3_double_mutants", double_mutant_panels, (frame, pairs, reach)),
        ("Fig4_paired_endpoints", pair_comparison, (frame,)),
        ("Fig5_permeability", permeability, (frame,)),
        ("SuppFig8_admission", absolute_admission, (frame, gates)),
    )
    for name, build, inputs in figures:
        fig = build(*inputs)
        fig.savefig(args.out_dir / f"{name}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()

"""Build the 494-parent RF-PepTune figure set from the verified delivery tables.

Evidence order: workflow and example, independent geometric retention, local
versus endpoint pair effects, search and instrument controls, Perm-directed paired
attribution, chemistry and a structural example. Supplementary panels audit
coverage, provenance, structural metrics and sensitivity.
"""
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
import argparse
import hashlib
import json
import warnings

import fitz
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, norm

TARGETS = ["MCL1", "MDM2", "GABARAP"]
U, W, P, A, F = ARMS = ["ungated", "w1_only", "pair_complete", "absolute_only", "perm_directed"]
LABEL = dict(zip(ARMS, ["Ungated", "W1-only", "Pair", "Abs-pair", "Perm-directed"]))
C = dict(zip(ARMS, ["#B64342", "#0F4D92", "#42949E", "#C97E24", "#147D6A"]))
C.update(parent="#7A8699", abs_w1="#D1A455", abs_pair="#84684A")
INK, GRAY, LINE, PALE = "#1F2937", "#5A6577", "#CBD5E1", "#EFF4F8"
TARGET_COLOR = dict(zip(TARGETS, ["#3F5575", "#8E6A46", "#578573"]))
PHENO = ["#184976", "#D98236", "#459B82", "#CBD5E1"]
REG = "boltz2_registered_rmsd_A"
CYCLIC = "boltz2_rmsd_A"
OK = "pair_and_parent_geometry_qc_pass"
P1 = "P1_delta_permeability_endpoint_minus_pool"
P2 = "P2_delta_TPSA_endpoint_minus_pool"
SEED = 20260828
FIGURE_WIDTH_MM = 183
MM_PER_INCH = 25.4
REVIEW_DPI = 300
AA_GROUPS = {"Acidic":"DE", "Basic":"HKR", "Polar":"NQST", "Aliph.":"AILMV",
             "Arom.":"FWY", "Cys":"C", "Gly":"G", "Pro":"P"}
AA_COLOR = dict(zip(AA_GROUPS, ["#C66C69", "#7D9BC2", "#82AC9C", "#98A9B6",
                                "#C9A368", "#DFC56C", "#9EA8BB", "#7093BB"]))
CLASS = {a: k for k, chars in AA_GROUPS.items() for a in chars}
mpl.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":6.4, "text.color":INK,
    "axes.labelsize":7.0, "axes.labelcolor":INK, "axes.edgecolor":GRAY,
    "axes.linewidth":0.85, "axes.spines.top":False, "axes.spines.right":False,
    "axes.titlepad":5, "xtick.labelsize":6.2, "ytick.labelsize":6.2,
    "xtick.color":GRAY, "ytick.color":GRAY, "xtick.major.size":2.7,
    "ytick.major.size":2.7, "legend.fontsize":6.1, "legend.frameon":False,
    "svg.fonttype":"none", "pdf.fonttype":42, "figure.facecolor":"white",
    "axes.facecolor":"white", "savefig.facecolor":"white", "savefig.dpi":600,
})


def truth(x):
    return x.astype(str).str.lower().isin({"true", "1", "1.0", "yes"})


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csv(prefix):
    return pd.read_csv(next(BUNDLE.glob(f"{prefix}*.csv")), low_memory=False)


def js(prefix):
    return json.loads(next(BUNDLE.glob(f"{prefix}*.json")).read_text())


def bootstrap(values, null=0, reps=20_000):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n < 3:
        return dict(n=n, estimate=float(a.mean()) if n else None, low=None, high=None, p=None)
    state = np.random.default_rng(SEED)
    draws = np.concatenate([
        a[state.integers(n, size=(1000, n))].mean(axis=1) for _ in range(reps // 1000)
    ])
    low, high = np.quantile(draws, [.025, .975])
    return dict(n=n, estimate=float(a.mean()), low=float(low), high=float(high),
                p=float(min(1, 2 * min((draws <= null).mean(), (draws >= null).mean()))))


def pstr(p):
    return "P < 0.0001" if p < 0.0001 else f"P = {p:.4f}"


def wilson(k, n):
    p = np.asarray(k) / n
    q = norm.ppf(.975) ** 2 / n
    mid = (p + q / 2) / (1 + q)
    diff = np.sqrt(q * (p * (1 - p) + q / 4)) / (1 + q)
    return 100 * p, 100 * (mid - diff), 100 * (mid + diff)


def recount_rejections(pairs, basis=REG, thresholds=()):
    records = []
    for (pid, target, question), rows in pairs.loc[truth(pairs[OK])].groupby(
        ["parent_id", "target", "question"], sort=True
    ):
        fail = rows.loc[rows.arm.eq("both_models_fail"), basis].dropna().to_numpy()
        passed = rows.loc[rows.arm.eq("both_models_pass"), basis].dropna().to_numpy()
        if not len(fail) or not len(passed):
            continue
        comp = fail[:, None] - passed
        records.append({
            "parent_id":pid, "target":target, "question":question,
            "pos":(comp > 0).mean() + .5 * (comp == 0).mean(),
            "log":np.log(fail[fail > 0]).mean() - np.log(passed[passed > 0]).mean(),
            **{cut:100 * ((fail >= cut).mean() - (passed >= cut).mean()) for cut in thresholds},
        })
    return pd.DataFrame(records)


class Data:
    def __init__(self):
        self.parent = csv("00_cohort").sort_values("parent_id")
        self.end = csv("01_").sort_values("parent_id", kind="stable")
        self.post = csv("02_posthoc_ungated_baseline")
        self.pairs = csv("04_fig3_rejection_pairs")
        self.cut = csv("04_fig3_cutoffs").query("cohort_scope == 'merged_all' and rmsd_basis == @REG")
        self.q1 = csv("05_fig4a")
        self.arm4 = csv("05_fig4b_arm4")
        self.inv = csv("05_fig4c_paired")
        self.pool = js("05_fig4c_pool")["scopes"]["merged_all/All"]
        self.reach = csv("05_fig4d_reachability")
        self.gates = pd.DataFrame(js("05_fig4d_gate")["gate_breakdown"])
        self.bind = csv("06_fig5a")
        self.random = csv("06_fig5b")
        self.arm5 = csv("06_fig5def")
        self.t1 = csv("07_").query("cohort_scope == 'merged_all'").set_index("table1_row")
        self.st1 = csv("08_").query("cohort_scope == 'merged_all'")
        self.witness = js("09_")
        self.meta = json.loads((BUNDLE / "03_fig1c_pymol_triplet/triplet_metadata.json").read_text())
        self.pyqc = json.loads((PYMOL / "QC_report.json").read_text())
        self.e = self.end[truth(self.end[OK]) & truth(self.end.boltz2_closed_le_1p5A) &
                          self.end[REG].notna()]
        self.by_arm = {k: self.e[self.e.arm.eq(k)] for k in ARMS}
        self.recount = recount_rejections(self.pairs, thresholds=sorted(self.cut.cutoff_A.unique()))
        self.a5 = self.arm5.dropna(subset=[P1, P2]).sort_values("parent_id")
        self.endpoint_wide = self.end.pivot(index="parent_id", columns="arm",
                                           values=[REG, "delta_perm", "all4_positive", "meets_joint_summary"])
        self.flow = self.reach.groupby("regime")[["n_depth_1","n_depth_2","n_depth_3","n_depth_4"]]
        self.reach_wide = self.reach.pivot(index=["parent_id", "target"], columns="regime",
                                          values=["n_depth_2", "n_depth_4"])
        self.seq_counts = self.substitutions()
        self.counts = []
        self.checks = []
        self.notes = [
            "Figure 2a uses the five-arm, registered, closure-valid ECDF. The Pair vs Ungated "
            "difference at 3 Å is +22.3 pp with those denominators.",
            "Figure 2c's +63/+75 quantities denote unique endpoint availability relative to the matching "
            "post-hoc gate. Its color segments separately identify the Boltz-2 RMSD <3 Å subset.",
            "Figure 3b uses the 13 archived thresholds (1.00–5.00 Å). Figure 3c strata are "
            "recomputed from the pair rows and bootstrap-resampled by parent within each stratum.",
            "Figure 4a's shrinkage compares Ungated and W1-only medians at depth 4. "
            "Figures 4d/e use Abs-pair minus Ungated, the contrast identified by the locked Table 1.",
            "Figure 5a uses the distribution of parent-level feasible-pool means. The locked bundle "
            "does not contain per-parent candidate-level 90th percentiles. The dashed line marks "
            "the 90th percentile across the 457 parent-level means.",
            "Figure 6a net flux divides by all substitution events within each arm. Figure 6c and "
            "Supplementary Figure 5 use the same eight classes and all substitution-event denominators. "
            "Perm-directed net glycine flux is +8.8%. Acidic → Pro is +6.9 pp and Polar → Pro is +2.7 pp.",
            "Figure 6d marks the five variable positions observed among the archived parent and "
            "its two displayed GABARAP endpoints: 2, 11, 14, 15 and 16.",
            "Supplementary Figure 6 uses all-four-positive joint success with AF-Multimer or Boltz-2. "
            "The unmeasured AF endpoints are visible as a separate segment. The forest uses all 494 "
            "matched parent slots and 100,000 bootstrap draws, with missing endpoints as joint failures.",
            "Supplementary Figure 7 uses (W₁ states + 1)/(pair-complete states + 1) for finite contraction "
            "ratios. The pseudocount is displayed. Its W₂ exclusion metric uses depth-2 reachable counts.",
        ]

    def used(self, panel, before, after, rule):
        self.counts.append(dict(panel=panel, n_before=int(before), n_after=int(after),
                                excluded=int(before-after), rule=rule))

    def comparison(self, label, observed, locked, tol=1e-10):
        passed = bool(np.isclose(observed, locked, rtol=0, atol=tol))
        self.checks.append(dict(comparison=label, observed=float(observed), locked=float(locked), passed=passed))
        if not passed:
            raise ValueError(f"{label}: {observed} differs from locked {locked}")

    def verify(self):
        sums = dict((name, digest) for digest, name in
                    (line.split(maxsplit=1) for line in (BUNDLE / "SHA256SUMS.txt").read_text().splitlines()))
        sources = [f for f in BUNDLE.iterdir() if f.is_file() and f.suffix in (".csv", ".json")]
        sources += [BUNDLE / "03_fig1c_pymol_triplet/triplet_metadata.json"]
        hashes = {}
        for source in sources:
            key = source.relative_to(BUNDLE).as_posix()
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if sums.get(key) != digest:
                raise ValueError(f"Locked source hash differs: {key}")
            hashes[key] = digest
        assert self.parent.parent_id.is_unique and len(self.parent) == 494
        assert not self.end.duplicated(["parent_id", "arm"]).any() and len(self.end) == 2470
        assert set(self.end.parent_id) == set(self.parent.parent_id) and len(self.e) == 2422
        assert self.witness["rdkit_verified"] == self.witness["rdkit_unique_sequences_union"] == 70451
        assert self.pyqc["pass"] and len(self.pyqc["panels"]) == 9
        for filename, info in self.pyqc["panels"].items():
            source = PYMOL / filename
            with Image.open(source) as im:
                assert im.mode == "RGBA" and list(im.size) == info["size_px"]
                assert abs(im.info["dpi"][0]-600) < .01
                im.verify()
            hashes[f"PyMOL/{filename}"] = hashlib.sha256(source.read_bytes()).hexdigest()
        self.used("All inputs: closure-verified endpoints", len(self.end), len(self.e),
                  "Registered RMSD, geometry QC and Boltz-2 terminal C–N ≤1.5 Å.")
        ex = self.recount.query("question == 'ExpB'").set_index("parent_id").sort_index()
        q2 = self.recount.query("question == 'Q2'").set_index("parent_id").sort_index()
        tb = self.t1
        values = {
            1:self.q1[f"pair_complete_win_{REG}"], 2:self.q1[f"w1_minus_pair_complete_{REG}"],
            3:self.q1[f"missing_pair_complete_is_nonwin_{REG}"],
            4:self.q1[f"pair_complete_vs_ungated_win_{REG}"], 5:self.q1[f"w1_only_vs_ungated_win_{REG}"],
            6:q2.pos, 7:ex.pos, 8:ex.log, 9:ex[1.5],
            10:self.arm4.mean_raw_delta_difference, 11:self.arm4[f"tail3_pp_{REG}"],
            12:self.arm4[f"geometry_rank_win_{REG}"], 13:self.inv.mean_raw_delta,
            14:self.inv.delta_tpsa_A2, 15:self.inv.delta_hbd, 16:self.arm5[P1],
            17:self.arm5[P2], 18:self.arm5[f"tail3_pp_{REG}"], 19:self.arm5.all4_positive_perm_directed,
        }
        for row, x in values.items():
            locked = tb.loc[row]
            stat = bootstrap(pd.to_numeric(x, errors="coerce"), 0 if row in (8,19) else locked.null_or_margin)
            self.comparison(f"Table 1 row {row} n", stat["n"], locked.n_parents)
            for key, field in [("estimate","estimate"),("low","ci_low"),("high","ci_high")]:
                value = np.exp(stat[key]) if row == 8 else stat[key]
                self.comparison(f"Table 1 row {row} {field}", value, locked[field])
            if row != 19:
                self.comparison(f"Table 1 row {row} bootstrap P", stat["p"], locked.p_raw)
        cutoffs = self.cut.query("target in ['All', 'MCL1', 'MDM2', 'GABARAP'] and question == 'ExpB'")
        for target, rows in cutoffs.groupby("target"):
            part = ex if target == "All" else ex.loc[ex.target.eq(target)]
            for row in rows.itertuples(index=False):
                values_at_cutoff = part[row.cutoff_A]
                label = f"Exp B {target}, ≥{row.cutoff_A:.2f} Å"
                self.comparison(f"{label} n", len(values_at_cutoff), row.n_parents)
                self.comparison(f"{label} tail difference (pp)", values_at_cutoff.mean(), row.estimate)
        for target, group in self.e.groupby("target"):
            for arm, data in group.groupby("arm"):
                locked = self.st1.query(
                    "target == @target and arm == @arm and outcome == 'RMSD >3 Å' and rmsd_basis == @REG"
                ).iloc[0]
                self.comparison(f"Supplementary Table 1 {target} {arm} n", len(data), locked.n_parents)
                self.comparison(f"Supplementary Table 1 {target} {arm} RMSD >3 Å",
                                data[REG].gt(3).mean(), locked.estimate)
        assert len(self.a5) == 457
        return hashes

    def substitutions(self):
        merged = self.e.merge(self.parent[["parent_id", "seed_sequence"]], on="parent_id", validate="many_to_one")
        counts = {}
        for arm, part in merged.groupby("arm"):
            counts[arm] = Counter()
            for a, b in zip(part.seed_sequence, part.endpoint_seq):
                if len(a) != len(b):
                    raise ValueError("The locked endpoint length differs from its parent.")
                counts[arm].update((i, j) for i, j in zip(a, b) if i != j)
        return counts

    def flux(self, arm, aa):
        obs = self.seq_counts[arm]
        return 100 * sum(n * (int(b == aa) - int(a == aa)) for (a,b),n in obs.items()) / sum(obs.values())

    def matrix(self, arm):
        obs = self.seq_counts[arm]
        keys = list(AA_GROUPS)
        matrix = np.zeros((len(keys), len(keys)))
        for (a, b), n in obs.items():
            matrix[keys.index(CLASS[a]), keys.index(CLASS[b])] += n
        return 100 * matrix / matrix.sum()

    def case(self, target):
        entry = next(item for item in self.meta["targets"] if item["target"] == target)
        pid = entry["parent_id"]
        return self.parent.set_index("parent_id").loc[pid], self.e.query("parent_id == @pid").set_index("arm")


def board(height, nrows, ncols, *, hspace=.59, wspace=.29, margin=(13, 4, 12, 12), **ratios):
    fig = plt.figure(figsize=(FIGURE_WIDTH_MM / MM_PER_INCH, height / MM_PER_INCH), facecolor="white")
    left, right, bottom, top = margin
    grid = fig.add_gridspec(nrows,ncols,left=left/183,right=1-right/183,bottom=bottom/height,
                           top=1-top/height,hspace=hspace,wspace=wspace,**ratios)
    return fig, grid


def panel(fig, span, letter, title, subtitle=None, *, plain=False):
    ax = fig.add_subplot(span, label=letter)
    offset = 14
    ax.annotate(letter,(0,1),xycoords="axes fraction",xytext=(0,offset),textcoords="offset points",
                fontsize=8.7,fontweight="bold",va="baseline",annotation_clip=False)
    ax.annotate(title,(0,1),xycoords="axes fraction",xytext=(13,offset),textcoords="offset points",
                fontsize=7,fontweight="bold",va="baseline",annotation_clip=False)
    if subtitle:
        ax.annotate(subtitle,(0,1),xycoords="axes fraction",xytext=(0,3),textcoords="offset points",
                    fontsize=5.8,color=GRAY,va="baseline",annotation_clip=False)
    if plain:
        ax.set_axis_off()
    return ax


def legend(fig, names=ARMS, y=.989, labels=None, colors=None):
    labels = LABEL if labels is None else labels
    colors = C if colors is None else colors
    handles = [Line2D([0,1],[0,0],color=colors[k],lw=1.9,label=labels[k]) for k in names]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98,y),ncol=len(names),
               borderaxespad=0, columnspacing=1.15, handlelength=1.35, handletextpad=.45)


def asinh(ax, axis="x", ticks=(0,1,3,5,10,20,40)):
    getattr(ax, f"set_{axis}scale")("asinh",linear_width=1)
    getattr(ax, f"{axis}axis").set_major_locator(FixedLocator(ticks))
    getattr(ax, f"{axis}axis").set_major_formatter(StrMethodFormatter("{x:g}"))


def plain_log(axis):
    superscript = str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    axis.set_major_formatter(FuncFormatter(
        lambda value, _: f"10{str(round(np.log10(value))).translate(superscript)}" if value > 0 else ""
    ))


def ygrid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, alpha=.58, lw=.5)


def effect(ax, value, low, high, y, color=INK):
    ax.errorbar(value,y,xerr=[[value-low],[high-value]],fmt="o",ms=3.6,
                color=color,elinewidth=1.1,capsize=2,zorder=4)


def strip(ax, values, x, color, *, extent=.12, size=5):
    a = np.sort(np.asarray(values, dtype=float))
    a = a[np.isfinite(a)]
    order = np.arange(len(a))
    offset = ((order * 0.61803398875) % 1 - .5) * 2 * extent
    ax.scatter(x+offset,a,s=size,color=color,alpha=.28,lw=0,rasterized=True)


def density(ax, x, y, color, xspan, yspan, *, asinh_x=False, alpha=.9):
    x = np.asarray(x)
    y = np.asarray(y)
    u = np.linspace(np.arcsinh(xspan[0]) if asinh_x else xspan[0],
                    np.arcsinh(xspan[1]) if asinh_x else xspan[1],100)
    v = np.linspace(*yspan,100)
    uu,vv = np.meshgrid(u,v)
    kernel = gaussian_kde(np.vstack((np.arcsinh(x) if asinh_x else x, y)))
    z=kernel(np.vstack((uu.ravel(),vv.ravel()))).reshape(uu.shape)
    xx=np.sinh(uu) if asinh_x else uu
    ax.contour(xx,vv,z,levels=z.max()*np.array([.18,.39,.68]),colors=[color],linewidths=[.62,.84,1.0],alpha=alpha)


def embed(ax, filename, cell):
    picture = Image.open(PYMOL / filename)
    ix = ax.inset_axes(cell)
    ix.imshow(np.asarray(picture), aspect="equal", interpolation="none")
    ix.set_axis_off()
    ix.set_gid(filename)
    ix._rf_source_size = picture.size
    picture.close()
    return ix


def image_pair(ax, filenames, titles, footers, *, left=0, width=1, bottom=.10, height=.80):
    n=len(filenames)
    for i,(name,title,foot) in enumerate(zip(filenames,titles,footers)):
        start=left+i*width/n
        embed(ax,name,[start+.007,bottom,width/n-.014,height])
        ax.text(start+width/n/2, bottom+height+.025,title,fontsize=6.35,fontweight="bold",
                ha="center",va="bottom",transform=ax.transAxes)
        ax.text(start+width/n/2,bottom-.015,foot,fontsize=5.55,ha="center",va="top",transform=ax.transAxes,
                linespacing=1.12)


def label_num(x, decimals=1, pfx=""):
    return f"{pfx}{x:.{decimals}f}".replace("-", "−")


def diagram(ax,d):
    def rect(x,y,w,h,stroke,face="white",radius=.025,lw=.85):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.004,rounding_size={radius}",
                                   edgecolor=stroke,facecolor=face,lw=lw,transform=ax.transAxes))

    def text(x,y,s,*,color=INK,size=5.8,weight="normal",align="left"):
        ax.text(x,y,s,va="center",ha=align,fontsize=size,fontweight=weight,color=color,transform=ax.transAxes)

    xs=[.007,.250,.514,.771]
    ws=[.216,.221,.218,.221]
    titles=[("Stage 1","Upstream generation"),("Subsystem A","Property-blind 3D gate"),
            ("Subsystem B","Structure-blind refinement"),("Stage 4","Out-of-loop witnesses")]
    colors=[GRAY,C[W],C[F],C[P]]
    for x,w,ls,c in zip(xs,ws,titles,colors):
        rect(x,.075,w,.875,c)
        text(x+.012,.893,ls[0],color=c,weight="bold",size=6.4)
        text(x+.012,.829,ls[1],weight="bold",size=6.4)
    for x0,x1 in zip(xs, xs[1:]):
        i=xs.index(x0)
        ax.annotate("",(x1-.002,.50),(x0+ws[i]+.002,.50),xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>",color=GRAY,lw=.8,mutation_scale=7))
    ax.plot([.492,.492],[.115,.922],ls=(0,(2,2)),color=C[W],lw=.8,transform=ax.transAxes)
    for x in (.748,.754):
        ax.plot([x,x],[.115,.922],color=C[P],lw=.65,transform=ax.transAxes)
    text(.494,.025,"Mutual blindness · no scores in A · no AF in B",align="center",size=5.7)
    text(.748,.987,"One way · read once",align="center",size=5.7)
    x=xs[0]
    text(x+.012,.745,"RFpeptides · backbone QC",weight="bold")
    for i,s in enumerate(["Terminal C–N","Adjacent Cα","End-to-end Cα",
                          "AF agreement","Receptor fit"]):
        yy=.69-i*.049
        ax.plot([x+.013,x+.020,x+.026],[yy,yy-.008,yy+.012],transform=ax.transAxes,color=C[F],lw=.8)
        text(x+.031,yy,s,size=5.35)
    embed(ax,"pymol_fig1a_thumb_backbone.png",[x+.132,.353,.072,.237])
    text(x+.012,.322,"LigandMPNN",weight="bold")
    for i,(aa,clr) in enumerate(zip("DAPG",["#F4DBD9","#E2EAF1","#DDEAD9","#E3E7F1"])):
        rect(x+.015+.032*i,.215,.024,.053,LINE,clr,radius=.009,lw=.45)
        text(x+.027+.032*i,.242,aa,align="center",size=5.4)
    text(x+.012,.140,f"AfCycDesign · {len(d.parent)} parents",color=GRAY,size=5.5)
    x=xs[1]
    text(x+.012,.739,"Dual-model AF-Multimer",weight="bold")
    text(x+.012,.680,"Absolute and relative limits")
    text(x+.012,.595,"W₁ singletons · W₂ pairs",color=C[W],weight="bold")
    text(x+.012,.521,"R(A) compatibility graph")
    coords=np.array([[x+.059,.302],[x+.109,.437],[x+.158,.302]])
    ax.plot(*coords[[0,1,2,0]].T,transform=ax.transAxes,color=C[W],lw=.85)
    ax.scatter(*coords.T,s=20,transform=ax.transAxes,color="white",edgecolor=C[W],lw=.7,zorder=3)
    text(x+.049,.257,"a₁",size=5.5)
    text(x+.127,.455,"a₂",size=5.5)
    text(x+.157,.257,"a₃",size=5.5)
    dp=d.flow.median().n_depth_4
    text(x+.012,.217,"Median depth-4 states",size=5.3,weight="bold")
    for i,k in enumerate((U,W,P)):
        width=.18*np.log10(dp[k])/np.log10(dp[U])
        ax.add_patch(Rectangle((x+.014,.179-i*.015),width,.008,
                               color=C[k],lw=0,transform=ax.transAxes))
    text(x+.012,.114,f"{dp[U]/1e6:.2f}M → {dp[W]/1e3:.1f}k → {dp[P]/1e3:.1f}k",size=5.25)
    x=xs[2]
    text(x+.012,.750,"Pareto-MCTS",weight="bold")
    nodes=[(x+.051,.644,"Select"),(x+.165,.644,"Expand"),
           (x+.165,.491,"Evaluate"),(x+.051,.491,"Back up")]
    for xx,yy,l in nodes:
        text(xx,yy,l,align="center",size=5.35)
    for (sx,sy,tx,ty) in [(x+.087,.644,x+.128,.644),(x+.165,.611,x+.165,.529),
                           (x+.128,.491,x+.087,.491),(x+.051,.529,x+.051,.609)]:
        ax.annotate("",(tx,ty),(sx,sy),xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->",color=C[F],lw=.8,mutation_scale=6))
    for i,l in enumerate(["Perm.","Sol.","Non-foul.","Low haem."]):
        xx=x+.012+(i % 2)*.101
        yy=.399-(i//2)*.058
        rect(xx,yy,.089,.044,LINE,PALE,radius=.009,lw=.45)
        text(xx+.0445,yy+.022,l,align="center",size=5.25)
    text(x+.012,.260,"B2 · Symmetric Chebyshev",size=5.45)
    rect(x+.013,.128,.189,.091,C[F],"#EDF5F0",radius=.008,lw=.65)
    text(x+.022,.174,"Perm-directed · Guardrailed\nε-constraint",color=C[F],size=5.2,weight="bold")
    x=xs[3]
    text(x+.012,.742,"Boltz-2 3D",weight="bold")
    embed(ax,"pymol_fig1a_thumb_boltz2.png",[x+.049,.365,.129,.353])
    text(x+.012,.326,f"{100*truth(d.e.boltz2_closed_le_1p5A).mean():.1f}% closed · "
         f"{d.e.boltz2_terminal_cn_A.median():.2f} Å C–N",size=5.5)
    text(x+.012,.234,"RDKit 2D",weight="bold")
    text(x+.012,.170,f"{d.witness['rdkit_verified']:,} cyclic graphs",color=GRAY,size=5.5)


def fig1(d):
    f,g=board(152,2,2,height_ratios=[1.24,1],hspace=.44,wspace=.30,margin=(12,4,12,10))
    ax=panel(f,g[0,:],"a","Mutually blind design and independent witnesses",plain=True)
    diagram(ax,d)
    ax=panel(f,g[1,0],"b","Independent structure and permeability",
             "RMSD <3 Å and Δperm >0 · measured endpoints")
    xspan=(0,40)
    yspan=(d.e.delta_perm.min()-.025,d.e.delta_perm.max()+.03)
    ax.add_patch(Rectangle((0,0),3,yspan[1],facecolor="#EAF5EF",lw=0,zorder=-3))
    for arm in ARMS:
        q=d.by_arm[arm]
        ax.scatter(q[REG],q.delta_perm,s=5,alpha=.12,color=C[arm],lw=0,rasterized=True)
    for arm in (U,W):
        q=d.by_arm[arm]
        density(ax,q[REG],q.delta_perm,C[arm],xspan,yspan,asinh_x=True)
    a,b=(d.by_arm[k][[REG,"delta_perm"]].median().to_numpy() for k in (U,W))
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",color=INK,lw=1,mutation_scale=8))
    ax.axvline(3,color=C[U],lw=.85,ls="--")
    ax.axhline(0,color=GRAY,lw=.55)
    asinh(ax)
    ax.set(xlim=xspan,ylim=yspan,xlabel="Boltz-2 registered RMSD (Å)",ylabel="Δ permeability score")
    handles=[]
    for k in (U,W,P):
        a=d.by_arm[k]; pct=100*(a[REG].lt(3)&a.delta_perm.gt(0)).mean()
        handles.append(Line2D([],[],color=C[k],lw=1.25,label=f"{LABEL[k]} {pct:.1f}%"))
    ax.legend(handles=handles,loc="upper right",fontsize=6,handlelength=1.3,borderpad=.4)
    ax=panel(f,g[1,1],"c","MCL1 · displacement and shape retention",plain=True)
    parent,case=d.case("MCL1")
    foot=[f"{case.at[k,REG]:.2f} Å RMSD · C–N {case.at[k,'boltz2_terminal_cn_A']:.2f} Å\n"+
          ", ".join(f"{i}:{a}→{b}" for i,(a,b) in enumerate(zip(parent.seed_sequence,case.at[k,"endpoint_seq"]),1) if a!=b)
          for k in (U,W)]
    image_pair(ax,["pymol_fig1c_mcl1_ungated.png","pymol_fig1c_mcl1_w1.png"],
               [LABEL[U],LABEL[W]],foot,bottom=.18,height=.70)
    d.used("Fig. 1b",len(d.end),len(d.e),"All closure-valid points across five arms.")
    return f


def fig2(d):
    f,g=board(116,2,2,width_ratios=[1.06,1],hspace=.63,margin=(13,5,13,15))
    legend(f)
    delta=100*(d.by_arm[P][REG].lt(3).mean()-d.by_arm[U][REG].lt(3).mean())
    ax=panel(f,g[:,0],"a","Retention across RMSD thresholds",
             f"Pair vs Ungated at 3 Å · +{delta:.1f} pp")
    x=np.linspace(.5,5,181)
    for k in ARMS:
        vals=np.sort(d.by_arm[k][REG].to_numpy())
        mid,lo,hi=wilson(np.searchsorted(vals,x,side="left"),len(vals))
        ax.fill_between(x,lo,hi,color=C[k],alpha=.105,linewidth=0,step="post")
        ax.step(x,mid,color=C[k],lw=1.3,where="post")
    ax.axvline(3,color=C[U],lw=.9,ls="--")
    ax.set(xlim=(.5,5),ylim=(0,100),xlabel="Boltz-2 registered RMSD threshold (Å)",ylabel="Retained endpoints (%)")
    ygrid(ax)
    ax=panel(f,g[0,1],"b","Retention and joint success by target",
             "Filled: RMSD <3 Å · open: also Δperm >0")
    for ai,k in enumerate(ARMS):
        for ti,t in enumerate(TARGETS):
            rows=d.by_arm[k].query("target == @t")
            good=rows[REG].lt(3)
            for si,s in enumerate([good,good & rows.delta_perm.gt(0)]):
                mid,lo,hi=wilson(s.sum(),len(rows))
                ax.errorbar(ti+(ai-2)*.146+(.04 if si else -.024),mid,
                            yerr=[[mid-lo],[hi-mid]],fmt="o",ms=3.0,mew=.75,
                            mfc="white" if si else C[k],color=C[k],elinewidth=.75,capsize=1.3)
    ax.set(xticks=range(3),xticklabels=TARGETS,ylabel="Endpoints (%)",ylim=(40,100))
    ygrid(ax)
    ax=panel(f,g[1,1],"c","Parents recovered by in-loop admission",
             "Dark: recovered at <3 Å · pale: all post-hoc losses")
    for i,(k,gate) in enumerate([(W,"W1"),(P,"W1_W2")]):
        post=d.post.query("gate == @gate").set_index("parent_id").endpoint_seq.notna()
        arm=d.by_arm[k].set_index("parent_id")
        missed=arm.loc[~post.reindex(arm.index)]
        retained=int(missed[REG].lt(3).sum())
        lost=int((~post).sum())
        ax.barh(i,lost,color=PALE,height=.54,edgecolor="none")
        ax.barh(i,len(missed),color=C[k],alpha=.39,height=.54,edgecolor="none")
        ax.barh(i,retained,color=C[k],height=.54,edgecolor="none")
        ax.text(lost+1.4,i,f"+{len(missed)}/{lost}",va="center",fontsize=6.0)
    ax.set(yticks=[0,1],yticklabels=["W₁","W₂ pair"],xlabel="Post-hoc losses (parents)",xlim=(0,105))
    ax.invert_yaxis()
    d.used("Fig. 2a/b",len(d.end),len(d.e),"Boltz-2 RMSD and closure available.")
    d.used("Fig. 2c",2*len(d.parent),2*len(d.parent),"Parent slots retained for both matched gate comparisons.")
    return f


def fig3(d):
    f,g=board(118,2,2,width_ratios=[1.08,1],hspace=.69,margin=(13,5,13,13))
    ok=d.q1[f"w1_minus_pair_complete_{REG}"].notna()
    q=d.q1[ok]; dd=q[f"w1_minus_pair_complete_{REG}"]
    ax=panel(f,g[:,0],"a","Q1 endpoint comparison",
             f"{(dd>0).sum()} pair wins · {(dd==0).sum()} ties · {(dd<0).sum()} W₁ wins · "
             f"{pstr(d.t1.at[2,'p_raw'])}")
    ax.plot([0,40],[0,40],color=GRAY,ls="--",lw=.8,zorder=1)
    for take,color in [(dd.gt(0),C[P]),(dd.lt(0),C[W]),(dd.eq(0),C["parent"])]:
        ax.scatter(q.loc[take,f"{REG}_{W}"],q.loc[take,f"{REG}_{P}"],s=11,c=color,
                   alpha=.67,edgecolor="none",rasterized=True,zorder=3)
    asinh(ax); asinh(ax,"y")
    ax.set(xlim=(-.02,40),ylim=(-.02,40),xlabel="W1-only registered RMSD (Å)",
           ylabel="Pair registered RMSD (Å)")
    c=d.cut.query("target == 'All' and question == 'ExpB'").sort_values("cutoff_A")
    v=c[c.cutoff_A.eq(1.5)].iloc[0]
    ax=panel(f,g[0,1],"b","Exp B · rejection tail across cutoffs",
             f"At 1.5 Å · +{v.estimate:.2f} pp · {v.n_parents} parents")
    ax.fill_between(c.cutoff_A,c.ci_low,c.ci_high,color=C[P],alpha=.21,lw=0)
    ax.plot(c.cutoff_A,c.estimate,"o-",ms=2.2,lw=1.2,color=C[P])
    ax.axhline(0,color=GRAY,ls="--",lw=.7)
    ax.set(xlabel="RMSD threshold (Å)",ylabel="Fail − pass (pp)",xlim=(.94,5.06))
    ygrid(ax)
    ax=panel(f,g[1,1],"c","Distance-stratified probability",
             f"Exp B all {pstr(d.t1.at[7,'p_raw'])} · distal Q2 {pstr(d.t1.at[6,'p_raw'])}")
    ax.axvline(.5,color=GRAY,lw=.8,ls="--",zorder=0)
    bins=[(0,8,"<8 Å"),(8,12,"8–12 Å"),(12,np.inf,"≥12 Å")]
    rows=[]
    for l,h,lab in bins:
        use=d.pairs.query("question == 'ExpB' and ca_dist_A >= @l and ca_dist_A < @h")
        rows.append((lab,bootstrap(recount_rejections(use).pos,.5),C[P]))
    rows += [("Exp B all",bootstrap(d.recount.query("question == 'ExpB'").pos,.5),C[P]),
             ("Q2 ≥12 Å",bootstrap(d.recount.query("question == 'Q2'").pos,.5),C[W])]
    labels=[]
    for yi,(label,r,color) in enumerate(rows):
        effect(ax,r["estimate"],r["low"],r["high"],yi,color)
        labels.append(f"{label} · {r['n']}")
    ax.set(yticks=range(len(rows)),yticklabels=labels,xlabel="Probability of superiority",xlim=(.43,.64))
    ax.invert_yaxis()
    d.used("Fig. 3a",len(d.q1),len(q),"Both closure-valid registered endpoints required.")
    d.used("Fig. 3b/c Exp B",d.parent.parent_id.nunique(),v.n_parents,"Parent must have fail and pass observations.")
    return f


REGIMES = [U, "abs_w1", W, "abs_pair", P]
REGLABEL = {U:"Ungated","abs_w1":"Abs W₁",W:"W1-only","abs_pair":"Abs-pair",P:"W₁+W₂"}


def reach_lines(ax,d,regimes=REGIMES):
    for k in regimes:
        s=d.flow.get_group(k).to_numpy()
        a,b,c=np.quantile(s,[.25,.50,.75],axis=0)
        depth=np.arange(1,5)
        ax.fill_between(depth,np.maximum(a,1),np.maximum(c,1),color=C[k],alpha=.10,lw=0)
        ax.plot(depth,np.maximum(b,1),color=C[k],ls="-" if k in (U,W,P) else "--",
                marker="o",ms=2.8,lw=1.35)
    ax.set(yscale="log",ylim=(10,4e6),xticks=[1,2,3,4],xlabel="Edit depth",ylabel="Reachable states")
    plain_log(ax.yaxis)
    ygrid(ax)


def fig4(d):
    f,g=board(132,2,3,wspace=.49,hspace=.62,margin=(13,5,12,14))
    legend(f,REGIMES,labels=REGLABEL)
    dp=d.flow.median().n_depth_4
    fold=dp[U]/dp[W]
    ax=panel(f,g[0,:2],"a","Search-space contraction",
             f"{fold:.0f}× at depth 4 for W1-only · {100*(1-1/fold):.1f}% reduction · median and IQR")
    reach_lines(ax,d)
    ax=panel(f,g[0,2],"b","Gate rejection attribution")
    gate=d.gates.pivot_table(index="level",columns="reason",values="n_tested",aggfunc="sum")
    cats=["absolute_only","relative_only","joint"]
    denom=gate[cats].sum(axis=1)
    left=np.zeros(len(gate))
    for name,col in zip(cats,[C[A],C[W],"#A19AB2"]):
        length=100*(gate[name]/denom).to_numpy()
        ax.barh(range(len(gate)),length,left=left,height=.52,color=col,edgecolor="none")
        left+=length
    ax.set(yticks=range(len(gate)),yticklabels=["W₁","W₂"],xlabel="Rejected tests (%)",xlim=(0,100))
    ax.invert_yaxis()
    handles=[Line2D([],[],color=c,lw=3,label=s) for c,s in
             zip([C[A],C[W],"#A19AB2"],["Abs.","Rel.","Both"])]
    ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.0),ncol=3,
              fontsize=5.15,handlelength=.8,columnspacing=.7,borderaxespad=0)
    r=d.t1.loc[10]; ni=d.t1.loc[11]
    ax=panel(f,g[1,0],"c","Abs-pair vs W1-only",
             f"{r.estimate:+.4f} · {pstr(r.p_raw)}")
    z=d.arm4.mean_raw_delta_difference.dropna()
    ax.hist(z,bins=np.linspace(z.min(),z.max(),34),color=C[A],alpha=.66,rasterized=True)
    ax.axvline(0,color=GRAY,lw=.8,ls="--")
    ax.axvline(r.estimate,color=INK,lw=1)
    ax.set(xlabel="Paired raw-score difference",ylabel="Parents")
    ax.annotate(f">3 Å risk {ni.estimate:+.2f} pp · NI pass",(0,0),xycoords="axes fraction",
                xytext=(0,-31),textcoords="offset points",fontsize=5.4,color=GRAY,annotation_clip=False)
    inv=d.t1.loc[13]; pm=d.pool["matched"]
    ax=panel(f,g[1,1],"d","Frozen scorer",
             "Abs-pair minus Ungated")
    ax.axvline(0,color=GRAY,lw=.75,ls="--")
    effect(ax,inv.estimate,inv.ci_low,inv.ci_high,1,C[U])
    effect(ax,pm["estimate"],*pm["ci95"],0,C[A])
    ax.set(yticks=[0,1],yticklabels=["k = 51","All pairs"],ylim=(-.54,1.55),xlim=(-.025,.004),
           xticks=[-.02,-.01,0],
           xlabel="Mean raw-score difference")
    ax.text(.03,.95,f"{inv.estimate:+.4f} · {pstr(inv.p_raw)}",ha="left",va="top",fontsize=5.35,
            transform=ax.transAxes)
    ax.text(.03,.44,f"{pm['estimate']:+.4f} · {pm['n_parents']} parents",ha="left",va="top",
            fontsize=5.35,transform=ax.transAxes)
    ax=panel(f,g[1,2],"e","RDKit descriptors","Abs-pair minus Ungated",plain=True)
    rr=[("ΔTPSA (Å²)",d.t1.loc[14]),("ΔcLogP",d.st1.query(
         "target=='All' and outcome=='Instrument inversion cLogP contrast'").iloc[0]),
        ("ΔHBD",d.t1.loc[15])]
    for i,(label,row) in enumerate(rr):
        y=.86-.30*i
        ax.text(.01,y,label,weight="bold",fontsize=6.15,va="center",transform=ax.transAxes)
        ax.text(.01,y-.118,f"{row.estimate:+.2f}  [{row.ci_low:+.2f}, {row.ci_high:+.2f}]",
                fontsize=5.75,va="center",color=C[F],transform=ax.transAxes)
    ax.text(.01,.030,f"TPSA NI +5 Å² · {pstr(d.t1.at[14,'p_raw'])}",
            fontsize=5.35,ha="left",transform=ax.transAxes,color=GRAY)
    d.used("Fig. 4a",494*5,len(d.reach),"All five reachability regimes for every parent.")
    d.used("Fig. 4c",len(d.arm4),len(z),"Both arms supply score and structure for the paired comparison.")
    d.used("Fig. 4d/e",len(d.inv),int(inv.n_parents),"Both Abs-pair and Ungated endpoints supply the contrast.")
    d.used("Fig. 4d matched control",len(d.parent),pm["n_parents"],"Both pools support k=51 draws.")
    return f


def fig5(d):
    f,g=board(148,2,2,wspace=.36,hspace=.57,margin=(15,5,13,13))
    legend(f)
    heads=["low_hemolysis","solubility","nonfouling","permeability"]
    hc=["#687D9B","#A8C2D4","#7CB4A5","#C49B63"]
    ax=panel(f,g[0,0],"a","Chebyshev binding and pool context",
             "Binding-head attribution among selected endpoints",plain=True)
    u=ax.inset_axes([.16,.53,.82,.45])
    left=np.zeros(5)
    vals=d.bind.groupby("arm").binding_chebyshev_head.value_counts(normalize=True)
    for h,c in zip(heads,hc):
        pct=np.array([100*vals.get((k,h),0) for k in ARMS])
        u.barh(np.arange(len(ARMS))*.9,pct,left=left,color=c,height=.61,edgecolor="none")
        left+=pct
    u.set(yticks=np.arange(len(ARMS))*.9,yticklabels=[LABEL[k] for k in ARMS],xlim=(0,100))
    u.invert_yaxis()
    u.legend(handles=[Line2D([],[],color=c,lw=2.5,label=l) for c,l in zip(
        hc,["Low haem.","Sol.","Non-foul.","Perm."])],ncol=4,
        bbox_to_anchor=(0,-.38),loc="upper left",fontsize=5.20,handlelength=.8,columnspacing=.6,
        borderaxespad=0)
    v=ax.inset_axes([.16,.06,.82,.21])
    pools=d.a5.pool_mean_delta_perm_perm_directed.to_numpy()
    v.hist(pools,bins=25,color=C[F],alpha=.63,rasterized=True)
    v.axvline(np.quantile(pools,.9),lw=.85,ls="--",color=INK)
    v.set(yticks=[],xlabel="Perm-directed pool mean Δperm · dashed: 90th percentile")
    ax=panel(f,g[0,1],"b","Perm-directed moves beyond its feasible pool",
             f"{len(d.a5)} paired parents · {d.t1.at[16,'estimate']:+.4f} · {pstr(d.t1.at[16,'p_raw'])}")
    paired=d.a5[["pool_mean_delta_perm_perm_directed","delta_perm_perm_directed"]].to_numpy()
    line=np.stack((np.tile([0,1],(len(paired),1)),paired),axis=2)
    ax.add_collection(LineCollection(line,color=C[F],alpha=.093,linewidth=.36,rasterized=True))
    center=paired.mean(axis=0)
    ax.plot([0,1],center,"o-",ms=4.5,lw=2.4,color=C[F],markeredgecolor="white",markeredgewidth=.65)
    ax.set(xlim=(-.20,1.20),ylim=(min(paired.min()-.025,-.04),paired.max()+.04),
           xticks=[0,1],xticklabels=["Feasible-pool mean","Perm-directed selected"],ylabel="Δ permeability score")
    ygrid(ax)
    ax=panel(f,g[1,0],"c","Orthogonal physicochemical shift",
             f"Selected − pool TPSA {d.t1.at[17,'estimate']:+.1f} Å² · {pstr(d.t1.at[17,'p_raw'])}")
    xy=d.a5[["pool_mean_delta_perm_perm_directed","pool_mean_delta_tpsa_A2_perm_directed"]].to_numpy()
    end=d.a5[["delta_perm_perm_directed","delta_tpsa_A2_perm_directed"]].to_numpy()
    ax.add_collection(LineCollection(np.stack((xy,end),axis=1),color=C[F],alpha=.09,
                                     linewidth=.34,rasterized=True))
    for v,k,style in [(xy,"parent","o"),(end,F,"o")]:
        ax.scatter(*v.T,s=6,color=C[k],alpha=.29,lw=0,marker=style,rasterized=True)
    ax.annotate("",xy=end.mean(axis=0),xytext=xy.mean(axis=0),
                arrowprops=dict(arrowstyle="-|>",lw=1.35,color=INK,mutation_scale=10))
    ax.set(xlabel="Δ permeability score",ylabel="ΔTPSA (Å²)")
    ax.autoscale_view()
    ax=panel(f,g[1,1],"d","Guardrails and 3D non-inferiority",
             f"{100*d.t1.at[19,'estimate']:.1f}% of Perm-directed endpoints improve all four scores",plain=True)
    u=ax.inset_axes([.15,.42,.83,.56])
    data=d.by_arm[F]
    cols=["delta_sol","delta_nf","delta_low_hem"]
    for i,c in enumerate(cols):
        values=data[c].dropna().to_numpy()
        strip(u,values,i,C[F],extent=.19,size=5.5)
        q=np.quantile(values,[.25,.5,.75])
        u.plot([i,i],[q[0],q[2]],lw=1.8,color=INK,solid_capstyle="round")
        u.plot(i,q[1],"o",ms=3,color=INK)
    u.axhline(0,color=GRAY,lw=.75,ls="--")
    u.set(xticks=[0,1,2],xticklabels=["ΔSol.","ΔNon-foul.","ΔLow haem."],ylabel="Δ score")
    v=ax.inset_axes([.15,.06,.83,.16])
    ni=d.t1.loc[18]
    v.axvline(0,color=LINE,lw=.8)
    v.axvline(ni.null_or_margin,color=C[U],ls="--",lw=1)
    effect(v,ni.estimate,ni.ci_low,ni.ci_high,0,C[F])
    v.set(xlim=(-5,7),ylim=(-.48,.52),yticks=[],xticks=[-5,0,5],xlabel="Perm-directed − W₁ risk >3 Å (pp)")
    ax.text(.17,.286,f"{ni.estimate:+.2f} pp  [{ni.ci_low:+.2f}, {ni.ci_high:+.2f}] · {pstr(ni.p_raw)}",
            va="center",fontsize=5.5,transform=ax.transAxes)
    d.used("Fig. 5a",len(d.end),len(d.bind),"All measured endpoints with recorded binding-head identity.")
    d.used("Fig. 5b/c",len(d.arm5),len(d.a5),"Both selected and own pool readouts present.")
    d.used("Fig. 5d Boltz-2",len(d.arm5),ni.n_parents,"Registered closure-valid matched Perm-directed and W₁ endpoints.")
    return f


def heat(ax, matrix, *, diff=False, annotate=True, vmax=None):
    cmap="RdBu_r" if diff else "YlGnBu"
    vmax = (7.5 if diff else np.nanmax(matrix)) if vmax is None else vmax
    hm=ax.imshow(matrix,cmap=cmap,vmin=-vmax if diff else 0,vmax=vmax,interpolation="nearest",aspect="auto")
    labels=list(AA_GROUPS)
    ax.set(xticks=np.arange(8),yticks=np.arange(8),xticklabels=labels,yticklabels=labels,
           xlabel="To class",ylabel="From class")
    ax.tick_params(axis="both",length=0,pad=2)
    if annotate:
        for (i,j),val in np.ndenumerate(matrix):
            if not diff or abs(val)>=2:
                ax.text(j,i,f"{val:+.1f}" if diff else f"{val:.1f}",
                        va="center",ha="center",fontsize=5.4,fontweight="bold" if diff else "normal",
                        color="white" if abs(val)>.61*vmax else INK)
    return hm


def sequence_plate(ax, labels, sequences, *, x=.16, width=.83, y=.91, height=.45):
    rows=len(sequences)
    n=len(sequences[0])
    dirty=[i for i in range(n) if len({s[i] for s in sequences})>1]
    for i in dirty:
        ax.plot(x+width*(i+.5)/n,y+.04,"o",color=C[W],ms=1.9,transform=ax.transAxes,clip_on=False)
    for idx,(label,s) in enumerate(zip(labels,sequences)):
        yy=y-(idx+.5)*height/rows
        ax.text(x-.014,yy,label,fontsize=5.8,va="center",ha="right",transform=ax.transAxes)
        for col,l in enumerate(s):
            changed=l!=sequences[0][col]
            pos=x+width*col/n
            color=AA_COLOR[CLASS[l]]
            cap=FancyBboxPatch((pos+.002,yy-height*.35/rows),width/n-.004,height*.7/rows,
                               boxstyle="round,pad=0,rounding_size=.009",lw=.54 if changed else 0,
                               facecolor=color if changed else "#EDF0F3",edgecolor=INK,transform=ax.transAxes)
            ax.add_patch(cap)
            ax.text(pos+width/(2*n),yy,l,va="center",ha="center",fontsize=5.45,
                    fontweight="bold" if changed else "normal",transform=ax.transAxes)
    return dirty


def fig6(d):
    f,g=board(188,3,2,height_ratios=[.87,1,1.15],hspace=.52,wspace=.38,margin=(12,12,10,14))
    legend(f,[U,W,F])
    vals={k:{l:d.flux(k,l) for l in sorted(CLASS)} for k in (U,W,F)}
    aa=sorted(vals[F],key=vals[F].get,reverse=True)
    ax=panel(f,g[0,:],"a","Amino acid substitution flux",
             "Perm-directed · "+" · ".join(f"{l} {vals[F][l]:+.1f}%" for l in "PGE"))
    for i,k in enumerate((U,W,F)):
        ax.bar(np.arange(len(aa))+(i-1)*.23,[vals[k][l] for l in aa],.218,color=C[k],edgecolor="none")
    ax.axhline(0,color=GRAY,lw=.7)
    ax.set(xticks=np.arange(len(aa)),xticklabels=aa,ylabel="To − from (% of edits)",xlim=(-.65,19.65))
    ygrid(ax)
    selected=d.by_arm[F]
    ax=panel(f,g[1,0],"b","Permeability-associated chemistry",
             f"Perm-directed means · ΔHBD {selected.delta_hbd.mean():+.2f} · ΔHBA {selected.delta_hba.mean():+.2f}")
    xspan=(d.e.delta_clogp.min()-.20,d.e.delta_clogp.max()+.20)
    yspan=(d.e.delta_tpsa_A2.min()-5,d.e.delta_tpsa_A2.max()+5)
    ax.add_patch(Rectangle((0,yspan[0]),xspan[1],-yspan[0],facecolor="#EAF5EF",lw=0,zorder=-3))
    for k in ARMS:
        pair=d.by_arm[k][["delta_clogp","delta_tpsa_A2"]].dropna()
        ax.scatter(pair.iloc[:,0],pair.iloc[:,1],s=5,lw=0,color=C[k],alpha=.16,rasterized=True)
        if k in (U,W,F):
            density(ax,pair.iloc[:,0],pair.iloc[:,1],C[k],xspan,yspan)
    mean_u=d.by_arm[U][["delta_clogp","delta_tpsa_A2"]].mean()
    mean_f=d.by_arm[F][["delta_clogp","delta_tpsa_A2"]].mean()
    ax.annotate("",xy=mean_f,xytext=mean_u,arrowprops=dict(arrowstyle="-|>",lw=1.1,color=INK,mutation_scale=9))
    ax.axvline(0,color=GRAY,lw=.62); ax.axhline(0,color=GRAY,lw=.62)
    ax.set(xlim=xspan,ylim=yspan,xlabel="ΔcLogP",ylabel="ΔTPSA (Å²)")
    delta=d.matrix(F)-d.matrix(W)
    i=list(AA_GROUPS)
    ax=panel(f,g[1,1],"c","Residue-class redistribution",
             f"Perm-directed − W₁ · Acidic to Pro {delta[0,7]:+.1f} pp · Polar to Pro {delta[2,7]:+.1f} pp")
    hm=heat(ax,delta,diff=True)
    ca=ax.inset_axes([1.025,.14,.027,.70])
    f.colorbar(hm,cax=ca,ticks=[-7.5,0,7.5])
    ca.tick_params(labelsize=5.4,length=1.8,pad=1.4)
    ax=panel(f,g[2,:],"d","GABARAP · peptide sequence, scores and independent structure",plain=True)
    pt,case=d.case("GABARAP")
    sequence_plate(ax,["Parent","Ungated","Perm-directed"],
                   [pt.seed_sequence,case.at[U,"endpoint_seq"],case.at[F,"endpoint_seq"]],
                   x=.070,width=.40,y=.935,height=.32)
    metrics=["delta_perm","delta_sol","delta_nf","delta_low_hem","delta_tpsa_A2"]
    ax.text(.02,.530,"Outcome",color=GRAY,fontsize=5.55,transform=ax.transAxes)
    ax.text(.388,.530,"Ungated",color=C[U],fontsize=5.55,ha="center",transform=ax.transAxes)
    ax.text(.453,.530,"Perm-directed",color=C[F],fontsize=5.55,ha="center",transform=ax.transAxes)
    for j,(label,col) in enumerate(zip(["ΔPerm.","ΔSol.","ΔNon-foul.","ΔLow haem.","ΔTPSA (Å²)"],metrics)):
        y=.446-j*.089
        z=abs(case.loc[[U,F],col]).max()
        ax.text(.02,y,label,fontsize=5.75,va="center",transform=ax.transAxes)
        for offset,k in [(.017,U),(-.017,F)]:
            a=case.at[k,col]
            ax.barh(y+offset,.20*abs(a)/z,left=.158,height=.024,color=C[k],
                    edgecolor="none",transform=ax.transAxes)
        ax.text(.39,y,f"{case.at[U,col]:+.2f}",fontsize=5.6,ha="center",va="center",
                color=C[U],transform=ax.transAxes)
        ax.text(.453,y,f"{case.at[F,col]:+.2f}",fontsize=5.6,ha="center",va="center",
                color=C[F],transform=ax.transAxes)
    image_pair(ax,["pymol_fig6d_gabarap_ungated.png","pymol_fig6d_gabarap_arm5.png"],
               [LABEL[U],LABEL[F]],[f"{case.at[k,REG]:.2f} Å RMSD" for k in (U,F)],
               left=.49,width=.51,bottom=.13,height=.72)
    d.used("Fig. 6a–c",len(d.end),len(d.e),"All available measured endpoints; mutation plots compare the requested arms.")
    return f


def counts_bars(ax, x, k, n, color, *, shift=0, width=.22):
    m,lo,hi=wilson(k,n)
    xx=np.asarray(x)+shift
    ax.bar(xx,m,width=width,color=color,edgecolor="none",alpha=.74)
    ax.errorbar(xx,m,yerr=[m-lo,hi-m],fmt="none",ecolor=color,elinewidth=.85,capsize=1.7)


def supp1(d):
    f,g=board(138,2,2,hspace=.65,wspace=.37,margin=(13,5,13,12))
    ax=panel(f,g[0,0],"a","Cohort by target and batch",
             f"{len(d.parent)} parents across three targets")
    census=pd.crosstab(d.parent.target,d.parent.cohort_batch).reindex(TARGETS)
    a,b=census["original_334"].to_numpy(),census["new_mdm2_gabarap_only"].to_numpy()
    ax.barh(np.arange(3),a,height=.53,color=C["parent"],edgecolor="none",label="Initial batch")
    ax.barh(np.arange(3),b,left=a,height=.53,color=C[F],edgecolor="none",label="Expansion")
    for i,n in enumerate(a+b):
        ax.text(n+4,i,str(n),fontsize=6.0,va="center")
    ax.set(yticks=np.arange(3),yticklabels=TARGETS,xlabel="Parents",xlim=(0,330))
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax=panel(f,g[0,1],"b","Peptide length coverage",
             "Registered parent lengths by target")
    x=np.arange(12,19)
    bottom=np.zeros(7)
    for t in TARGETS:
        n=d.parent.query("target == @t").length_aa.value_counts().reindex(x,fill_value=0).to_numpy()
        ax.bar(x,n,bottom=bottom,color=TARGET_COLOR[t],width=.69,edgecolor="none",label=t)
        bottom+=n
    ax.set(xticks=x,xlabel="Residues (aa)",ylabel="Parents")
    ax.legend(loc="upper left",ncol=1)
    ax=panel(f,g[1,0],"c","Parent structure and physicochemistry",
             "Median and IQR by target",plain=True)
    for i,(field,name) in enumerate([("af_parent_plddt","AF parent pLDDT"),
                                     ("parent_tpsa_A2","Parent TPSA (Å²)"),
                                     ("parent_perm_raw","Parent permeability score")]):
        aa=ax.inset_axes([.18, .74-.34*i, .80, .21])
        for yi,t in enumerate(TARGETS):
            data=d.parent.query("target == @t")[field]
            lo,v,hi=np.quantile(data,[.25,.50,.75])
            effect(aa,v,lo,hi,yi,TARGET_COLOR[t])
        aa.set(yticks=np.arange(3),yticklabels=TARGETS,xlabel=name,ylim=(-.4,2.4))
        aa.tick_params(axis="both",labelsize=5.3,pad=1)
        aa.xaxis.label.set_size(5.4)
        aa.xaxis.labelpad=1
    support=pd.DataFrame(next(value for key, value in d.witness.items() if key.endswith("_cohort_length_support"))).query("scope == 'merged_all'")
    ax=panel(f,g[1,1],"d","CycPeptMPDB observed-length applicability",
             "Parents in lengths represented in training data")
    assays=list(support.assay.unique())
    for i,k in enumerate(assays):
        ss=support.query("assay == @k").set_index("target").reindex(TARGETS+["All"])
        ax.bar(np.arange(4)+(i-(len(assays)-1)/2)*.24,100*ss.fraction_with_length_support,
               width=.22,color=[C[W],C[A],C[F],C[P]][i],label=k,edgecolor="none")
    ax.set(xticks=range(4),xticklabels=TARGETS+["All"],ylabel="Parents supported (%)",ylim=(0,105))
    ax.legend(loc="upper left",ncol=min(3,len(assays)),fontsize=5.6)
    d.used("Supp. Fig. 1",494,len(d.parent),"No parent exclusions.")
    return f


def supp2(d):
    f,g=board(157,2,2,height_ratios=[1.04,1],hspace=.59,wspace=.34,margin=(13,6,13,11))
    ax=panel(f,g[0,:],"a","MDM2 · variants and registered structures",plain=True)
    pt,case=d.case("MDM2")
    order=[U,W,F]
    sequence_plate(ax,["Parent",*[LABEL[k] for k in order]],
                   [pt.seed_sequence,*case.loc[order,"endpoint_seq"]],
                   x=.068,width=.425,y=.83,height=.52)
    ax.text(.066,.143,"Blue dots mark variable positions.",fontsize=5.65,color=GRAY,transform=ax.transAxes)
    image_pair(ax,[f"pymol_supp2a_mdm2_{name}.png" for name in ("ungated","w1","arm5")],
               [LABEL[k] for k in order],[f"{case.at[k,REG]:.2f} Å RMSD" for k in order],
               left=.515,width=.485,bottom=.17,height=.67)
    ax=panel(f,g[1,0],"b","Independent head-to-tail closure",
             "Boltz-2 endpoints and AF-Multimer model-0 parents")
    vals=[d.e.boltz2_terminal_cn_A,d.parent.af_model0_terminal_cn_A]
    for i,(part,k) in enumerate(zip(vals,[F,"parent"])):
        strip(ax,part,i,C[k],extent=.20,size=4.1)
        med=part.median()
        ax.plot([i-.13,i+.13],[med,med],color=INK,lw=1.3)
    ax.axhline(1.5,color=C[U],lw=.85,ls="--")
    asinh(ax,"y",ticks=[1,1.5,2,3,5,10,20])
    ax.set(xlim=(-.38,1.38),xticks=[0,1],
           xticklabels=[f"Boltz-2 · {vals[0].le(1.5).sum():,}/{len(vals[0]):,} closed\nmedian {vals[0].median():.2f} Å",
                        f"AF m0 · {vals[1].le(1.5).sum()}/{len(vals[1])} closed\nmedian {vals[1].median():.2f} Å"],
           ylabel="Terminal C–N (Å)")
    ax=panel(f,g[1,1],"c","Receptor Kabsch alignment residual",
             f"Median {d.e.kabsch_target_residual_A.median():.2f} Å · "
             f"95th percentile {d.e.kabsch_target_residual_A.quantile(.95):.2f} Å")
    r=d.e
    xx=np.linspace(0,r.kabsch_target_residual_A.max()+.02,130)
    for i,t in enumerate(TARGETS):
        obs=np.sort(r.query("target == @t").kabsch_target_residual_A.to_numpy())
        kernel=gaussian_kde(obs)(xx)
        ax.fill_between(xx,i,i+.29*kernel/kernel.max(),color=TARGET_COLOR[t],alpha=.27,lw=0)
        y=i-.05-.18*((np.arange(len(obs))*0.61803398875)%1)
        ax.scatter(obs,y,s=4.5,color=TARGET_COLOR[t],lw=0,alpha=.23,rasterized=True)
        lo,md,hi=np.quantile(obs,[.25,.5,.75])
        effect(ax,md,lo,hi,i-.025,TARGET_COLOR[t])
    ax.set(yticks=range(3),yticklabels=TARGETS,xlim=(0,xx[-1]),ylim=(-.37,2.47),
           xlabel="Target Cα residual (Å)")
    ax.invert_yaxis()
    d.used("Supp. Fig. 2b Boltz-2",len(d.end),len(d.e),"Endpoint witnesses with closure QC.")
    d.used("Supp. Fig. 2b AF m0",len(d.parent),d.parent.af_model0_terminal_cn_A.count(),"All AF m0 parents.")
    d.used("Supp. Fig. 2c",len(d.e),d.e.kabsch_target_residual_A.count(),"All closure-valid endpoint residuals.")
    return f


def supp3(d):
    f,g=board(131,2,2,hspace=.61,wspace=.36,margin=(14,6,12,13))
    gates=["W1","W1_W2","Boltz_lt3"]
    cols=[C[W],C[P],C["parent"]]
    labels=["W₁ post-hoc","W₂ post-hoc","Boltz-2 <3 Å"]
    ax=panel(f,g[0,0],"a","Post-hoc attrition",
             "No selected candidate among the post-hoc survivors")
    for j,k in enumerate(gates):
        sizes=[d.post.loc[d.post.gate.eq(k)&d.post.target.eq(t),"endpoint_seq"] for t in TARGETS]
        counts_bars(ax,np.arange(3),[s.isna().sum() for s in sizes],np.array([len(s) for s in sizes]),
                    cols[j],shift=(j-1)*.24)
    handles=[Line2D([],[],color=c,lw=3,label=l) for c,l in zip(cols,labels)]
    f.legend(handles=handles,loc="upper left",bbox_to_anchor=(.077,.992),ncol=3,
             fontsize=5.8,handlelength=1,columnspacing=.85,borderaxespad=0)
    ax.set(xticks=range(3),xticklabels=TARGETS,ylim=(0,80),ylabel="Parents lost (%)")
    ygrid(ax)
    ax=panel(f,g[0,1],"b","Post-hoc and Perm-directed score ceilings",
             "All matched-by-target endpoints · horizontal ticks are maxima")
    for i,t in enumerate(TARGETS):
        for j,(g1,k) in enumerate([(d.post.query("gate == 'Boltz_lt3'"),"parent"),(d.by_arm[F],F)]):
            vals=g1.query("target == @t").delta_perm.dropna()
            x=i+(j-.5)*.34
            strip(ax,vals,x,C[k],extent=.11)
            ax.plot([x-.10,x+.10],[vals.max()]*2,color=C[k],lw=1.25,solid_capstyle="round")
    ax.set(xticks=range(3),xticklabels=TARGETS,ylabel="Selected Δpermeability")
    f.legend(handles=[Line2D([],[],color=C[k],lw=2,label=l) for k,l in
                       [("parent","Boltz-2 post-hoc"),(F,"Perm-directed")]],
             loc="upper left",bbox_to_anchor=(.595,.992),ncol=2,fontsize=5.8,
             handlelength=1,columnspacing=.85,borderaxespad=0)
    ax=panel(f,g[1,0],"c","Query-budget utilization","All 2,470 logged search runs")
    for i,k in enumerate(ARMS):
        vals=d.end.query("arm == @k").n_scored_states
        strip(ax,vals,i,C[k],extent=.18,size=4.5)
        md=vals.median()
        ax.plot([i-.15,i+.15],[md]*2,color=C[k],lw=1.25)
    ax.axhline(256,color=GRAY,ls="--",lw=.8)
    ax.set(xticks=range(5),xticklabels=[LABEL[k] if k!=P else "Pair" for k in ARMS],
           ylabel="Scored states")
    ax=panel(f,g[1,1],"d","Boltz-2 witness coverage",
             "Available endpoints vs post-hoc candidate witnesses")
    total=d.end.groupby("arm").size().reindex(ARMS)
    measured=d.e.groupby("arm").size().reindex(ARMS)
    ax.barh(np.arange(5),100*measured/total,color=[C[x] for x in ARMS],edgecolor="none",height=.55)
    p=d.post.query("gate == 'Boltz_lt3'")
    frac=100*p.n_boltz_scored.sum()/(p.n_boltz_scored+p.n_boltz_unscored).sum()
    ax.barh(5,frac,color=C["parent"],edgecolor="none",height=.55)
    for i,(k,n) in enumerate(zip(measured,total)):
        ax.text(100*k/n-2,i,f"{k}/{n}",fontsize=5.45,ha="right",va="center",color="white")
    ax.text(frac+2,5,f"{frac:.1f}%",fontsize=5.65,va="center")
    ax.set(yticks=np.arange(6),yticklabels=[LABEL[k] for k in ARMS]+["Post-hoc pool"],
           xlabel="Coverage (%)",xlim=(0,104),ylim=(-.6,5.6))
    ax.invert_yaxis()
    d.used("Supp. Fig. 3 search slots",len(d.end),d.end.n_scored_states.count(),"All logged budgets.")
    d.used("Supp. Fig. 3 post-hoc",len(d.post),len(d.post),"Each parent × gate slot is retained.")
    return f


def supp4(d):
    f,g=board(143,2,2,hspace=.64,wspace=.45,margin=(14,7,14,12))
    legend(f,TARGETS,labels={k:k for k in TARGETS},colors=TARGET_COLOR)
    ax=panel(f,g[0,0],"a","Exp B tails by target",
             "Fail minus pass · parent bootstrap intervals")
    for t in TARGETS:
        part=d.cut.query("target == @t and question == 'ExpB'").sort_values("cutoff_A")
        ax.fill_between(part.cutoff_A,part.ci_low,part.ci_high,color=TARGET_COLOR[t],alpha=.16,lw=0)
        ax.plot(part.cutoff_A,part.estimate,"o-",color=TARGET_COLOR[t],lw=1.1,ms=2.2)
    ax.axhline(0,color=GRAY,ls="--",lw=.75)
    ax.set(xlabel="Registered RMSD threshold (Å)",ylabel="Tail difference (pp)")
    ax=panel(f,g[0,1],"b","Rejection effect by distance",
             "Exp B · intervals reflect parent resampling")
    ax.axvline(.5,color=GRAY,lw=.75,ls="--")
    ranges=[(0,8,"<8"),(8,12,"8–12"),(12,np.inf,"≥12")]
    for i,(lo,hi,label) in enumerate(ranges):
        for j,t in enumerate(TARGETS):
            sample=d.pairs.query("target == @t and question == 'ExpB' and ca_dist_A >= @lo and ca_dist_A < @hi")
            r=recount_rejections(sample)
            if len(r)>=3:
                a=bootstrap(r.pos,.5)
                effect(ax,a["estimate"],a["low"],a["high"],i+(j-1)*.23,TARGET_COLOR[t])
    ax.set(yticks=range(3),yticklabels=[l+" Å" for _,_,l in ranges],xlabel="Probability of superiority")
    ax.invert_yaxis()
    ax=panel(f,g[1,0],"c","Registered and forward-cyclic RMSD",
             f"All {len(d.e):,} closure-valid endpoints")
    ax.plot([0,40],[0,40],ls="--",lw=.8,color=GRAY)
    for t in TARGETS:
        q=d.e.query("target == @t")
        ax.scatter(q[REG],q[CYCLIC],color=TARGET_COLOR[t],s=6,lw=0,alpha=.31,rasterized=True)
    asinh(ax); asinh(ax,"y")
    ax.set(xlim=(-.02,40),ylim=(-.02,40),xlabel="Registered RMSD (Å)",ylabel="Forward-cyclic RMSD (Å)")
    ax=panel(f,g[1,1],"d","RMSD basis sensitivity",
             "Registered minus forward-cyclic RMSD")
    for i,t in enumerate(TARGETS):
        q=d.e.query("target == @t")
        delta=q[REG]-q[CYCLIC]
        strip(ax,delta,i,TARGET_COLOR[t],size=4.5)
        q1,md,q3=np.quantile(delta,[.25,.50,.75])
        ax.plot([i,i],[q1,q3],color=INK,lw=1.4)
        ax.plot(i,md,"o",color=INK,ms=3)
    asinh(ax,"y",ticks=[0,.5,1,2,4,8])
    ax.set(xticks=range(3),xticklabels=TARGETS,ylabel="Difference (Å)")
    d.used("Supp. Fig. 4c/d",len(d.end),len(d.e),"Both residue-indexing definitions on the same closure-valid structures.")
    return f


def supp5(d):
    f,g=board(174,3,2,height_ratios=[.88,.82,1.18],hspace=.69,wspace=.40,margin=(14,7,13,13))
    for i,(var,title,units,rowid) in enumerate([(P1,"Perm-directed permeability attribution","Δpermeability",16),
                                                (P2,"Perm-directed TPSA attribution","ΔTPSA (Å²)",17)]):
        ax=panel(f,g[0,i],"ab"[i],title, "Selected endpoint minus own feasible-pool mean")
        ax.axvline(0,color=GRAY,ls="--",lw=.75)
        for j,t in enumerate(TARGETS+["All"]):
            part=d.a5 if t=="All" else d.a5.query("target == @t")
            v=bootstrap(part[var])
            target=d.st1.query("target == @t and table1_row == @rowid").iloc[0]
            d.comparison(f"Supplementary Table 1 {t} row {rowid} point estimate",v["estimate"],target.estimate)
            effect(ax,v["estimate"],v["low"],v["high"],j,TARGET_COLOR.get(t,C[F]))
        ax.set(yticks=range(4),yticklabels=TARGETS+["All"],xlabel=units)
        ax.invert_yaxis()
    ax=panel(f,g[1,:],"c","Selected endpoint versus random feasible state",
             "1 − probability a uniformly drawn state reaches or exceeds the selected Δperm")
    for i,k in enumerate(ARMS):
        q=d.random.query("arm == @k")
        strip(ax,100*(1-q.random_uniform_pr_delta_perm_ge_endpoint),i,C[k],extent=.25,size=5)
        stat=bootstrap(100*(1-q.random_uniform_pr_delta_perm_ge_endpoint))
        x,lo,hi=stat["estimate"],stat["low"],stat["high"]
        ax.errorbar(i,x,yerr=[[x-lo],[hi-x]],fmt="o",ms=3.4,lw=1.35,capsize=2,color=INK)
    ax.set(xticks=range(5),xticklabels=[f"{LABEL[k]} · {sum(d.random.arm.eq(k))}" for k in ARMS],
           ylabel="Selected wins (%)",ylim=(-3,103))
    ygrid(ax)
    mx=max(d.matrix(k).max() for k in (W,F))
    for i,k in enumerate([W,F]):
        ax=panel(f,g[2,i],"de"[i],f"{LABEL[k]} · class substitutions",
                 f"Percent of {sum(d.seq_counts[k].values()):,} residue edits")
        h=heat(ax,d.matrix(k),vmax=mx)
        view=ax.inset_axes([1.025,.12,.025,.75])
        f.colorbar(h,cax=view)
        view.tick_params(labelsize=5.25,pad=1.25,length=1.65)
    d.used("Supp. Fig. 5a/b",len(d.arm5),len(d.a5),"Both candidate endpoint and pool means present.")
    d.used("Supp. Fig. 5c",len(d.end),len(d.random),"Random comparator available for eligible parent × arm pools.")
    return f


def quadrants(ax,df,arms,structure, *, missing=None):
    values=[]
    for arm in arms:
        q=df.query("arm == @arm")
        pp=truth(q.all4_positive)
        ss=structure(q)
        known=~missing(q) if missing is not None else pd.Series(True,index=q.index)
        groups=[pp & ss,pp & ~ss,~pp & ss,~pp & ~ss]
        values.append([100*(x & known).mean() for x in groups]+[100*(~known).mean()])
    a=np.array(values)
    left=np.zeros(len(a))
    for col,color in enumerate(PHENO+["#ECEFF3"]):
        ax.barh(range(len(a)),a[:,col],left=left,color=color,edgecolor="none",height=.56)
        left+=a[:,col]
    ax.set(yticks=range(len(a)),yticklabels=[LABEL[k] for k in arms],xlim=(0,100),xlabel="Parents or endpoints (%)")
    ax.invert_yaxis()


def supp6(d):
    f,g=board(138,2,2,hspace=.64,wspace=.42,margin=(19,6,13,14))
    handles=[Line2D([],[],color=color,lw=3,label=mark) for color,mark in
             zip(PHENO+["#ECEFF3"],["P+/S+","P+/S−","P−/S+","Neither","AF missing"])]
    f.legend(handles=handles,loc="upper right",bbox_to_anchor=(.98,.990),ncol=5,handlelength=1.2,
             columnspacing=1.0,borderaxespad=0)
    ax=panel(f,g[0,0],"a","Independent Boltz-2 quadrants",
             "P+ all four scores · S+ registered RMSD ≤3 Å")
    quadrants(ax,d.e,ARMS,lambda rows:rows[REG].le(3))
    ax=panel(f,g[0,1],"b","In-loop AF-Multimer quadrants",
             "P+ all four scores · S+ in-loop dual-model pass")
    quadrants(ax,d.end,[U,W,P],lambda rows:truth(rows.in_workflow_af_pass),
              missing=lambda rows:rows.in_workflow_af_pass.isna())
    ax=panel(f,g[1,0],"c","Boltz-2 joint success by target",
             "All four scores positive and registered RMSD ≤3 Å")
    for i,k in enumerate(ARMS):
        for j,t in enumerate(TARGETS):
            q=d.by_arm[k].query("target == @t")
            mid,lo,hi=wilson((truth(q.all4_positive)&q[REG].le(3)).sum(),len(q))
            ax.errorbar(j+(i-2)*.145,mid,yerr=[[mid-lo],[hi-mid]],color=C[k],fmt="o",
                        ms=3.2,capsize=1.35,lw=.8)
    ax.set(xticks=range(3),xticklabels=TARGETS,ylabel="Joint success (%)",ylim=(35,98))
    ygrid(ax)
    ax=panel(f,g[1,1],"d","Calibration of Q1 joint gains",
             "Pair minus W₁ · paired 100,000 bootstrap draws")
    ax.axvline(0,color=GRAY,lw=.8,ls="--")
    wd=d.endpoint_wide
    af=wd["meets_joint_summary"].apply(truth).astype(int)
    values=[("In-loop AF",af[P]-af[W],C[A])]
    for t in (3,2):
        m=(wd[REG].le(t)&wd["all4_positive"].apply(truth)).astype(int)
        values.append((f"Boltz-2 ≤{t} Å",m[P]-m[W],C[P]))
    for i,(l,x,k) in enumerate(values):
        a=bootstrap(100*x,reps=100_000)
        effect(ax,a["estimate"],a["low"],a["high"],i,k)
        ax.text(a["high"]+1.25,i,f"{a['estimate']:+.1f} pp",fontsize=5.7,va="center",color=k)
    ax.set(yticks=range(3),yticklabels=[a[0] for a in values],xlabel="Joint success difference (pp)",xlim=(-8,42))
    ax.invert_yaxis()
    for k in [U,W,P]:
        old=d.st1.query("arm == @k and target == 'All' and outcome == 'Joint AF and model-native property success'").iloc[0]
        d.comparison(f"Supplementary Table 1 AF joint {k}",af[k].mean(),old.estimate)
    d.used("Supp. Fig. 6a/c",len(d.end),len(d.e),"All five measured Boltz-2 endpoint sets.")
    d.used("Supp. Fig. 6b/d",len(d.parent),len(wd),"Missing joint outcomes retained as non-success in the bootstrap.")
    return f


def supp7(d):
    f,g=board(139,2,2,hspace=.64,wspace=.35,margin=(14,6,13,13))
    names=["MDM2","GABARAP","MCL1","All"]
    dep2=d.reach_wide["n_depth_2"]
    dep4=d.reach_wide["n_depth_4"]
    ax=panel(f,g[0,0],"a","Additional W₂ exclusion",
             "Reduction in reachable depth-2 states relative to W₁")
    for i,t in enumerate(names):
        q=dep2 if t=="All" else dep2.xs(t,level="target")
        xx=(100*(1-q[P]/q[W].replace(0,np.nan))).dropna()
        strip(ax,xx,i,TARGET_COLOR.get(t,C[P]),extent=.20,size=5)
        q1,v,q3=np.quantile(xx,[.25,.50,.75])
        ax.plot([i,i],[q1,q3],color=INK,lw=1.5)
        ax.plot(i,v,"o",color=INK,ms=3.2)
        ax.text(i,102,f"{v:.1f}%",fontsize=5.55,ha="center")
    ax.set(xticks=range(4),xticklabels=names,ylim=(-4,110),ylabel="Depth-2 exclusion (%)")
    ax=panel(f,g[0,1],"b","Sequential contraction of the search space",
             "Ungated, W1-only and W₁+W₂ · median and IQR")
    reach_lines(ax,d,[U,W,P])
    legend(f,[U,W,P],labels=REGLABEL)
    smaller=dep4[P].lt(dep4[W])
    ax=panel(f,g[1,0],"c","Depth-4 contraction by parent",
             f"{smaller.sum()}/{len(smaller)} strict contractions · {100*smaller.mean():.1f}%")
    for t in TARGETS:
        part=dep4.xs(t,level="target")
        ax.scatter(part[W]+1,part[P]+1,s=7,color=TARGET_COLOR[t],lw=0,alpha=.47,rasterized=True)
    mx=max(dep4[W].max(),dep4[P].max())*1.18
    ax.plot([1,mx],[1,mx],color=GRAY,lw=.8,ls="--")
    ax.set(xscale="log",yscale="log",xlim=(.8,mx),ylim=(.8,mx),
           xlabel="W₁ depth-4 states + 1",ylabel="W₁+W₂ depth-4 states + 1")
    plain_log(ax.xaxis)
    plain_log(ax.yaxis)
    ax=panel(f,g[1,1],"d","Depth-4 contraction ratios",
             "W₁ / pair-complete, with +1 in both counts")
    for i,t in enumerate(names):
        q=dep4 if t=="All" else dep4.xs(t,level="target")
        ratios=(q[W]+1)/(q[P]+1)
        strip(ax,ratios,i,TARGET_COLOR.get(t,C[P]),extent=.21,size=4.5)
        q1,v,q3=np.quantile(ratios,[.25,.50,.75])
        ax.plot([i,i],[q1,q3],color=INK,lw=1.55)
        ax.plot(i,v,"o",color=INK,ms=3.0)
        ax.text(i,.94,f"{v:.2f}×",transform=ax.get_xaxis_transform(),ha="center",fontsize=5.45)
    ax.set(xticks=range(4),xticklabels=names,yscale="log",
           ylim=(.87,((dep4[W]+1)/(dep4[P]+1)).max()*3),ylabel="Paired contraction ratio")
    plain_log(ax.yaxis)
    d.used("Supp. Fig. 7a",len(dep2),int(dep2[W].gt(0).sum()),"W₁ depth-2 denominator must be nonzero.")
    d.used("Supp. Fig. 7b/c/d",len(d.parent),len(dep4),"All parents retained, with +1 for finite depth-4 ratios.")
    return f


FIGURES = dict(zip(
    [*[f"Fig{i}" for i in range(1,7)], *[f"SuppFig{i}" for i in range(1,8)]],
    [fig1,fig2,fig3,fig4,fig5,fig6,supp1,supp2,supp3,supp4,supp5,supp6,supp7],
))
TITLES = [
    "Mutually blind workflow and independent structural witness",
    "Gated search and post-hoc recovery",
    "Pair gates at the endpoint and in the rejected tail",
    "Reachability, shallow-stop ablation and instrument inversion",
    "Paired attribution of Perm-directed gains",
    "Substitution flux and the chemistry of retained poses",
    "Cohort composition and assay length coverage",
    "MDM2 anatomy, closure and alignment audits",
    "Post-hoc losses, query use and witness availability",
    "Rejection strata and RMSD basis sensitivity",
    "Perm-directed attribution by target and substitution matrices",
    "AF-Multimer and independent Boltz-2 calibration",
    "Parent-level W₂ contraction",
]


def image_audit(fig):
    records = []
    for ax in fig.axes:
        for sub in ax.child_axes:
            if not hasattr(sub, "_rf_source_size"):
                continue
            box = sub.get_window_extent()
            width,height=sub._rf_source_size
            rel = abs((box.width/box.height)/(width/height)-1)
            records.append({"png":sub.get_gid(),"native_pixels":[width,height],
                            "aspect_ratio_error":float(rel),"pass":bool(rel<1e-8)})
    return records


def export_audit(out, name, height_mm):
    expected_mm=(FIGURE_WIDTH_MM,height_mm)
    check_dimensions=lambda dim: bool(np.allclose(dim,expected_mm,atol=.001,rtol=0))
    with fitz.open(out/f"{name}.pdf") as pdf:
        page=pdf[0]
        pdf_mm=[v*MM_PER_INCH/72 for v in (page.rect.width,page.rect.height)]
        report={"pdf":{"page_mm":pdf_mm,"pages":len(pdf),"pass":
                len(pdf)==1 and check_dimensions(pdf_mm) and bool(page.get_text().strip())}}
    svg=ElementTree.parse(out/f"{name}.svg").getroot()
    svg_mm=[float(v)*MM_PER_INCH/72 for v in svg.attrib["viewBox"].split()[2:]]
    editable_text=svg.find(".//{http://www.w3.org/2000/svg}text") is not None
    report["svg"]={"page_mm":svg_mm,"editable_text":editable_text,
                   "pass":check_dimensions(svg_mm) and editable_text}
    for extension in ("tiff","png"):
        with Image.open(out/f"{name}.{extension}") as im:
            im.load()
            dpi=[float(value) for value in im.info.get("dpi",(0,0))]
            compression=im.info.get("compression") if extension=="tiff" else "lossless PNG"
            passes_compression=im.tag_v2.get(259)==5 if extension=="tiff" else im.format=="PNG"
            passes_size=np.allclose(im.size,np.asarray(expected_mm)/MM_PER_INCH*600,atol=1,rtol=0)
            report[extension]={"pixels":list(im.size),"dpi":dpi,"compression":compression,
                               "pass":bool(passes_size and passes_compression and
                                           np.allclose(dpi,(600,600),atol=.01,rtol=0))}
    return report


def build_figure(name, function, data, out, proof):
    figure = function(data)
    try:
        figure.canvas.draw()
        images = image_audit(figure)
        figure.savefig(out / f"{name}.pdf", dpi=600,
                       metadata={"Title": f"RF-PepTune | {name}", "Creator": "RF-PepTune"})
        figure.savefig(out / "previews" / f"{name}.png", dpi=REVIEW_DPI)
        if proof:
            return {"images": images}
        figure.savefig(out / f"{name}.svg", dpi=600)
        figure.savefig(out / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        figure.savefig(out / f"{name}.png", dpi=600)
        return {"images": images, "exports": export_audit(out, name, figure.get_figheight() * MM_PER_INCH)}
    finally:
        plt.close(figure)


def main():
    global BUNDLE, PYMOL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, required=True)
    parser.add_argument("--pymol-panels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proof", action="store_true", help="Write PDF and review PNG only")
    parser.add_argument("--figure", choices=FIGURES, action="append")
    args = parser.parse_args()
    BUNDLE, PYMOL = args.source_data.resolve(), args.pymol_panels.resolve()
    out = args.output.resolve()
    (out / "previews").mkdir(parents=True, exist_ok=True)
    data = Data()
    checksums = data.verify()
    selected = args.figure or list(FIGURES)
    results = {}
    for name in selected:
        print(f"Building {name}", flush=True)
        results[name] = build_figure(name, FIGURES[name], data, out, args.proof)
    write_json(out / "QC_summary.json", {
        "input_sha256": checksums, "locked_statistics_reconciled": data.checks,
        "data_counts": data.counts, "source_interpretation": data.notes, "figures": results,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

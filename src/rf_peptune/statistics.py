"""Manuscript statistics on matched parent-level observations."""

import numpy as np
from scipy.stats import binomtest, chi2

SEED = 20260828
REPS = 20_000


def bootstrap(values, null=0.0, statistic="mean", test=True, reps=REPS):
    x = np.array(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    value = np.median if statistic == "median" else np.mean
    if not n:
        return {"n_parents": 0, "estimate": None, "ci_low": None, "ci_high": None, "p_raw": None, "p": ""}
    if n < 3:
        return {"n_parents": n, "estimate": float(value(x)), "ci_low": None, "ci_high": None, "p_raw": None, "p": ""}
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([value(x[rng.integers(n, size=(min(1000, reps - start), n))], axis=1)
                            for start in range(0, reps, 1000)])
    low, high = np.quantile(draws, [.025, .975])
    p = float(min(1.0, 2 * min((draws <= null).mean(), (draws >= null).mean()))) if test else None
    return {
        "n_parents": n, "estimate": float(value(x)), "ci_low": float(low), "ci_high": float(high),
        "p_raw": p, "p": "" if p is None else "<0.0001" if p < 1e-4 else f"{p:.4f}",
    }


def exact_mcnemar(reference, comparison):
    ref, comp = np.asarray(reference, dtype=bool), np.asarray(comparison, dtype=bool)
    if ref.ndim != 1 or ref.shape != comp.shape:
        raise ValueError("McNemar requires equal-length vectors of paired binary outcomes")
    gains = int(np.count_nonzero(~ref & comp))
    losses = int(np.count_nonzero(ref & ~comp))
    p = binomtest(gains, gains + losses).pvalue if gains + losses else 1.0
    return {"gains": gains, "losses": losses, "p_mcnemar": float(p)}


def holm_bonferroni(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Provide one vector of finite probabilities")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p), dtype=float)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def probability_of_superiority(rejected, admitted):
    rejected, admitted = np.asarray(rejected, dtype=float), np.asarray(admitted, dtype=float)
    if not rejected.size or not admitted.size:
        raise ValueError("Both classes are required for within-parent PoS")
    return float((rejected[:, None] > admitted).mean() + .5 * (rejected[:, None] == admitted).mean())


def heterogeneity_wald(estimates, variances):
    values, var = np.asarray(estimates, dtype=float), np.asarray(variances, dtype=float)
    if (values.ndim != 1 or values.shape != var.shape or len(values) < 2
            or not np.isfinite(values).all() or not np.isfinite(var).all() or np.any(var <= 0)):
        raise ValueError("Provide at least two estimates with positive finite variances")
    weights = 1 / var
    weighted_mean = float(np.average(values, weights=weights))
    statistic = float(np.sum(weights * (values - weighted_mean) ** 2))
    df = len(values) - 1
    return {"weighted_mean": weighted_mean, "wald_chi2": statistic, "df": df,
            "p_wald": float(chi2.sf(statistic, df))}


def worst_case_posthoc_mcnemar(ref_fixed, comp_fixed, reference_missing):
    """Enumerate how missing comparators can fill the two discordant cells."""
    fixed = exact_mcnemar(ref_fixed, comp_fixed)
    missing = np.asarray(reference_missing, dtype=bool)
    best = 0.0
    maximizing = None
    for gain in range(int((~missing).sum()) + 1):
        for loss in range(int(missing.sum()) + 1):
            b, c = fixed["gains"] + gain, fixed["losses"] + loss
            p = float(binomtest(b, b + c).pvalue) if b + c else 1.0
            if p > best:
                best = p
                maximizing = {"gains": b, "losses": c}
    return {"maximum_p_mcnemar": best, "maximizing_table": maximizing}

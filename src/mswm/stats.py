"""The tests behind each research question, and the one function that runs them all.

Rank-based where nothing is adjusted for: Spearman for two continuous variables,
Mann-Whitney for two groups. The cohort comparison, which is adjusted for age, uses
a linear model with Quade's rank analysis of covariance beside it as a check. Every
test is two-sided.

Multiple comparisons, by family:
  FC (RQ1 to RQ4)   Benjamini-Hochberg across connections, within one exposure, one
                    bladder state and one FC analysis (ROI-to-ROI, seed-based, Yeo7)
  tracts (RQ5-RQ8)  Holm across the six tested tracts, within one measure and one
                    outcome. FA is the main family. MD is reported as exploratory.
  anything else     unadjusted, and labelled that way

RQ1 to RQ7 use the MSBladder cohort alone. RQ8 compares women across cohorts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from mswm.config import Config
from mswm.schemas import ANALYSIS_LABELS, COHORT_NAMES, HEALTHY, IOAB, MS, fc_column, parse_fc_column

STATES = ("full", "empty", "change")
SYMPTOM_OUTCOMES = [
    ("nbss_total", "NBSS total", "primary"),
    ("diary_voids_per_day", "Voids per day", "secondary"),
    ("diary_urgency_per_day", "Urgency episodes per day", "secondary"),
    ("diary_incontinence_per_day", "Incontinence episodes per day", "secondary"),
]
QUESTIONS = {
    "rq1_total_burden_fc": "RQ1. Total lesion burden and functional connectivity",
    "rq2_tract_lesion_fc": "RQ2. Lesion load in bladder-related tracts and functional connectivity",
    "rq3_tract_integrity_fc": "RQ3. White matter integrity in bladder-related tracts and functional connectivity",
    "rq4_whole_brain_fc": "RQ4. Whole-brain white matter integrity and functional connectivity",
    "rq5_lesion_vs_integrity": "RQ5. Lesion load and white matter integrity in the same tract",
    "rq6_detrusor_overactivity": "RQ6. Detrusor overactivity",
    "rq7_symptom_severity": "RQ7. Symptom severity",
    "rq8_cohorts": "RQ8. MS against idiopathic OAB against healthy controls",
}


def _rank_rows(a: np.ndarray) -> np.ndarray:
    return sps.rankdata(a, axis=1)


def _row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denom = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (a * b).sum(axis=1) / denom, np.nan)


def spearman(x, y, n_boot: int = 2000, seed: int = 0, min_n: int = 6) -> dict:
    """Spearman rho with a percentile bootstrap 95% interval.

    Pairs with a missing value are dropped. Too few pairs, or a variable with no
    variation, gives status 'skipped' and no numbers rather than a made-up result.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = int(len(x))
    out = {"test": "spearman", "estimate_name": "rho", "n": n,
           "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
           "statistic": np.nan, "p": np.nan, "status": "ok"}
    if n < min_n:
        out["status"] = f"skipped: n below {min_n}"
        return out
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        out["status"] = "skipped: no variation"
        return out
    res = sps.spearmanr(x, y)
    out["estimate"] = out["statistic"] = float(res.statistic)
    out["p"] = float(res.pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = _row_pearson(_rank_rows(x[idx]), _rank_rows(y[idx]))
    boot = boot[np.isfinite(boot)]
    if len(boot) >= n_boot // 2:
        out["ci_low"], out["ci_high"] = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return out


def mann_whitney(group1, group0, n_boot: int = 2000, seed: int = 0, min_n: int = 6) -> dict:
    """Mann-Whitney U for group1 against group0.

    estimate is the rank-biserial correlation: +1 when every group1 value is above
    every group0 value, -1 the other way round, 0 for no separation. shift is the
    Hodges-Lehmann estimate, the median of all group1 minus group0 differences, in
    the units of the variable, with a bootstrap 95% interval.
    """
    a = np.asarray(group1, dtype=float)
    b = np.asarray(group0, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n1, n0 = int(len(a)), int(len(b))
    out = {"test": "mann_whitney", "estimate_name": "rank_biserial", "n": n1 + n0,
           "n_group1": n1, "n_group0": n0,
           "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
           "shift": np.nan, "shift_ci_low": np.nan, "shift_ci_high": np.nan,
           "statistic": np.nan, "p": np.nan, "status": "ok"}
    if n1 + n0 < min_n or min(n1, n0) < 3:
        out["status"] = f"skipped: needs {min_n} in total and 3 per group"
        return out
    if np.ptp(np.concatenate([a, b])) == 0:
        out["status"] = "skipped: no variation"
        return out
    res = sps.mannwhitneyu(a, b, alternative="two-sided")
    u1 = float(res.statistic)
    out["statistic"], out["p"] = u1, float(res.pvalue)
    out["estimate"] = 2 * u1 / (n1 * n0) - 1
    out["shift"] = float(np.median(a[:, None] - b[None, :]))

    rng = np.random.default_rng(seed)
    ia = rng.integers(0, n1, size=(n_boot, n1))
    ib = rng.integers(0, n0, size=(n_boot, n0))
    rb, hl = np.empty(n_boot), np.empty(n_boot)
    # resamples x n1 x n0 differences, a slab at a time so a big cohort does not eat the memory
    step = max(1, 4_000_000 // (n1 * n0))
    for lo in range(0, n_boot, step):
        hi = min(lo + step, n_boot)
        diffs = a[ia[lo:hi]][:, :, None] - b[ib[lo:hi]][:, None, :]
        wins = (diffs > 0).sum(axis=(1, 2)) + 0.5 * (diffs == 0).sum(axis=(1, 2))
        rb[lo:hi] = 2 * wins / (n1 * n0) - 1
        hl[lo:hi] = np.median(diffs.reshape(hi - lo, -1), axis=1)
    out["ci_low"], out["ci_high"] = (float(v) for v in np.percentile(rb, [2.5, 97.5]))
    out["shift_ci_low"], out["shift_ci_high"] = (float(v) for v in np.percentile(hl, [2.5, 97.5]))
    return out


def quade_p(values, group, covariate) -> float:
    """Quade's rank analysis of covariance for two or more groups.

    Values and covariate are ranked, the value ranks are regressed on the covariate
    ranks, and the residuals are compared across groups with a one-way ANOVA.
    """
    y, a = np.asarray(values, dtype=float), np.asarray(covariate, dtype=float)
    g = np.asarray(group)
    ry, ra = sps.rankdata(y), sps.rankdata(a)
    resid = ry - np.polyval(np.polyfit(ra, ry, 1), ra)
    parts = [resid[g == level] for level in np.unique(g)]
    if len(parts) < 2 or np.ptp(resid) == 0 or min(len(p) for p in parts) < 2:
        return np.nan
    return float(sps.f_oneway(*parts).pvalue)


def adjusted_difference(values, group, covariate, n_boot: int = 2000, seed: int = 0,
                        min_n: int = 6) -> dict:
    """Difference between group 1 and group 0 at the same value of a covariate (age).

    A linear model, values ~ group + covariate, fitted by least squares. estimate is
    the group coefficient: how much higher group 1 is than group 0 at equal age, in
    the units of the variable. Its interval is a percentile bootstrap that resamples
    subjects within each group, and p is the usual t-test of the coefficient.
    std_effect is the estimate over the residual standard deviation. p_rank is
    Quade's rank analysis of covariance on the same two groups.
    """
    y = np.asarray(values, dtype=float)
    g = np.asarray(group, dtype=float)
    a = np.asarray(covariate, dtype=float)
    keep = np.isfinite(y) & np.isfinite(a) & np.isin(g, (0, 1))
    y, g, a = y[keep], g[keep], a[keep]
    n1, n0 = int((g == 1).sum()), int((g == 0).sum())
    out = {"test": "linear_model", "estimate_name": "adjusted_difference", "n": n1 + n0,
           "n_group1": n1, "n_group0": n0,
           "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "std_effect": np.nan,
           "statistic": np.nan, "p": np.nan, "p_rank": np.nan, "status": "ok"}
    if n1 + n0 < min_n or min(n1, n0) < 3:
        out["status"] = f"skipped: needs {min_n} in total and 3 per group"
        return out
    if np.ptp(y) == 0:
        out["status"] = "skipped: no variation"
        return out
    if np.ptp(a) == 0:
        out["status"] = "skipped: the covariate does not vary"
        return out

    def design(group_col, cov_col):
        return np.stack([np.ones_like(group_col), group_col, cov_col], axis=-1)

    x = design(g, a)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    dof = len(y) - 3
    resid = y - x @ beta
    s2 = float(resid @ resid) / dof
    se = np.sqrt(s2 * np.linalg.inv(x.T @ x)[1, 1])
    out["estimate"] = float(beta[1])
    if s2 > 0:
        out["statistic"] = float(beta[1] / se)
        out["p"] = float(2 * sps.t.sf(abs(out["statistic"]), dof))
        out["std_effect"] = float(beta[1] / np.sqrt(s2))
    out["p_rank"] = quade_p(y, g, a)

    rng = np.random.default_rng(seed)
    i1, i0 = np.flatnonzero(g == 1), np.flatnonzero(g == 0)
    idx = np.concatenate([i1[rng.integers(0, n1, size=(n_boot, n1))],
                          i0[rng.integers(0, n0, size=(n_boot, n0))]], axis=1)
    xb = design(g[idx], a[idx])
    # a resample in which everyone has the same age cannot separate age from the intercept
    usable = np.ptp(a[idx], axis=1) > 0
    boot = (np.linalg.pinv(xb[usable]) @ y[idx][usable][..., None])[:, 1, 0]
    if len(boot) >= n_boot // 2:
        out["ci_low"], out["ci_high"] = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return out


def omnibus(values, groups, covariate, min_n: int = 6) -> dict:
    """Do the groups differ at all, at equal age? F test of the group terms in y ~ group + age."""
    y, a = np.asarray(values, dtype=float), np.asarray(covariate, dtype=float)
    g = np.asarray(groups, dtype=object)
    keep = np.isfinite(y) & np.isfinite(a) & pd.notna(g)
    y, a, g = y[keep], a[keep], g[keep]
    levels = [lv for lv in pd.unique(g) if (g == lv).sum() >= 3]
    use = np.isin(g, levels)
    y, a, g = y[use], a[use], g[use]
    out = {"test": "linear_model_omnibus", "estimate_name": "F", "n": int(len(y)),
           "estimate": np.nan, "statistic": np.nan, "p": np.nan, "p_rank": np.nan,
           "status": "ok"}
    if len(levels) < 2 or len(y) < min_n or np.ptp(y) == 0:
        out["status"] = "skipped: needs two groups of 3 or more"
        return out
    dummies = np.column_stack([(g == lv).astype(float) for lv in levels[1:]])
    full = np.column_stack([np.ones(len(y)), dummies, a])
    reduced = np.column_stack([np.ones(len(y)), a])
    rss = [float(np.sum((y - m @ np.linalg.lstsq(m, y, rcond=None)[0]) ** 2)) for m in (full, reduced)]
    df1, df2 = len(levels) - 1, len(y) - full.shape[1]
    if df2 < 1 or rss[0] <= 0:
        out["status"] = "skipped: too few subjects for the model"
        return out
    f = ((rss[1] - rss[0]) / df1) / (rss[0] / df2)
    out["estimate"] = out["statistic"] = float(f)
    out["p"] = float(sps.f.sf(f, df1, df2))
    codes = np.array([levels.index(v) for v in g])
    out["p_rank"] = quade_p(y, codes, a)
    return out


def fdr_bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values. Missing p-values stay missing and are not counted."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values (family-wise). Missing p-values stay missing and are not counted."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def describe(values, min_cell_n: int = 1) -> dict:
    """n, mean, SD, median and quartiles. Below min_cell_n only n is given."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    out = {"n": int(len(v)), "mean": np.nan, "sd": np.nan,
           "median": np.nan, "q1": np.nan, "q3": np.nan, "suppressed": False}
    if len(v) == 0:
        return out
    if len(v) < min_cell_n:
        out["suppressed"] = True
        return out
    out["mean"] = float(v.mean())
    out["sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
    out["median"], out["q1"], out["q3"] = (float(x) for x in np.percentile(v, [50, 25, 75]))
    return out


# ---- which columns and which subjects play which part ----------------------------------

def lesion_burden(cfg: Config) -> list[tuple[str, str, str]]:
    """(role, label, column) for total burden. Volumes are adjusted for head size."""
    return [("primary", "Total lesion volume", "lesion_volume_adj_ml"),
            ("secondary", "Lesion count", "lesion_count"),
            ("secondary", "T1 black hole volume", "black_hole_volume_adj_ml")]


def tract_lesion(cfg: Config) -> list[tuple[str, str, str]]:
    return [("primary", f"{t} lesion volume", f"lesion_{t}_adj_ml") for t in cfg.tracts.tested]


def tract_integrity(cfg: Config, metric: str, suffix: str = "") -> list[tuple[str, str, str]]:
    role = "primary" if metric == "fa" else "exploratory"
    label = {"": "", "_nawm": " (normal-appearing)", "_allvox": " (all voxels)"}[suffix]
    return [(role, f"{t} {metric.upper()}{label}", f"{metric}_{t}{suffix}") for t in cfg.tracts.tested]


def whole_brain() -> list[tuple[str, str, str]]:
    return [("primary", "Whole-brain FA", "fa_wholebrain"), ("exploratory", "Whole-brain MD", "md_wholebrain")]


def in_cohort(table: pd.DataFrame, cohort: str) -> pd.Series:
    """True for the rows of one cohort. A subject with no clinical row is in none."""
    if "cohort" not in table.columns:
        return pd.Series(False, index=table.index)
    return table["cohort"].astype("string").str.lower().eq(cohort).fillna(False).astype(bool)


def women(table: pd.DataFrame) -> pd.Series:
    if "sex" not in table.columns:
        return pd.Series(False, index=table.index)
    return table["sex"].astype("string").str.lower().eq("female").fillna(False).astype(bool)


def fc_outcomes(table: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """(column, state, analysis, connection) for every FC column in the subject table."""
    return [(col, *parse_fc_column(col)) for col in table.columns if col.startswith("fc__")]


def fc_values(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The FC columns as they enter the tests.

    With fc_require_both_states on, a subject's full or empty value for a connection
    only counts when the other state is there too. The change column needs no such
    rule: it is either computed from both states or supplied as a difference.
    """
    cols = [c for c, *_ in fc_outcomes(table)]
    out = table[cols].apply(pd.to_numeric, errors="coerce")
    if not cfg.stats.fc_require_both_states:
        return out
    for col, state, analysis, connection in fc_outcomes(table):
        other = {"full": "empty", "empty": "full"}.get(state)
        if other is None:
            continue
        partner = fc_column(other, analysis, connection)
        out[col] = out[col].where(table[partner].notna()) if partner in out.columns else np.nan
    return out


def _row(question, role, exposure, outcome, result, **extra) -> dict:
    row = {"question": question, "role": role, "exposure": exposure, "outcome": outcome,
           "state": "", "analysis": "", "connection": "", "family": "", "q": np.nan,
           "p_holm": np.nan, "p_adjustment": "none", "note": ""}
    row.update(result)
    row.update(extra)
    return row


def _num(table: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(table[col], errors="coerce") if col in table.columns else pd.Series(
        np.nan, index=table.index)


def fc_block(table: pd.DataFrame, cfg: Config, question: str, exposures) -> list[dict]:
    """Every exposure against every FC connection, BH within exposure x state x analysis."""
    rows = []
    st = cfg.stats
    fc = fc_values(table, cfg)
    outcomes = fc_outcomes(table)
    for role, label, col in exposures:
        if col not in table.columns:
            continue
        x = _num(table, col)
        for state in STATES:
            here = [o for o in outcomes if o[1] == state]
            for analysis in dict.fromkeys(a for _, _, a, _ in here):
                family = f"{question} | {label} | {state} | {analysis}"
                block = []
                for fc_col, _, fc_analysis, connection in here:
                    if fc_analysis != analysis:
                        continue
                    res = spearman(x, fc[fc_col], st.bootstrap_resamples, st.seed, st.min_n)
                    outcome = f"FC {state}, {ANALYSIS_LABELS.get(analysis, analysis)}: {connection}"
                    block.append(_row(question, role, label, outcome, res, state=state, analysis=analysis,
                                      connection=connection, family=family,
                                      p_adjustment="fdr_bh across connections"))
                for row, q in zip(block, fdr_bh([r["p"] for r in block])):
                    row["q"] = float(q)
                rows.extend(block)
    return rows


def _holm_rows(rows: list[dict], family: str) -> list[dict]:
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = float(p)
        row["family"] = family
        row["p_adjustment"] = "holm across tracts"
    return rows


def _single(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["p_adjustment"] = "none"
    return rows


def lesion_vs_integrity(table: pd.DataFrame, cfg: Config) -> list[dict]:
    """RQ5: lesion load in a tract against FA (and MD) in the same tract."""
    st, q = cfg.stats, "rq5_lesion_vs_integrity"
    rows = []
    for metric, suffix, role in (("fa", "", "primary"), ("md", "", "exploratory"),
                                 ("fa", "_nawm", "secondary"), ("md", "_nawm", "exploratory")):
        block = []
        for t in cfg.tracts.tested:
            res = spearman(_num(table, f"lesion_{t}_adj_ml"), _num(table, f"{metric}_{t}{suffix}"),
                           st.bootstrap_resamples, st.seed, st.min_n)
            label = {"": "", "_nawm": ", normal-appearing"}[suffix]
            block.append(_row(q, role, f"{t} lesion volume", f"{t} {metric.upper()}{label}", res))
        rows += _holm_rows(block, f"{q} | {metric.upper()}{suffix}")
    return rows


def _exposure_sets(cfg: Config) -> list[tuple[str, list[tuple[str, str, str]], bool]]:
    """(family name, exposures, Holm across them) used by RQ6 and RQ7."""
    return [
        ("total burden", lesion_burden(cfg), False),
        ("tract lesion volume", tract_lesion(cfg), True),
        ("tract FA", tract_integrity(cfg, "fa"), True),
        ("tract MD", tract_integrity(cfg, "md"), True),
        ("whole brain", whole_brain(), False),
    ]


def detrusor_overactivity(table: pd.DataFrame, cfg: Config) -> list[dict]:
    """RQ6: each measure in patients with DO against those without."""
    st, q = cfg.stats, "rq6_detrusor_overactivity"
    group = _num(table, "do_present")
    rows = []
    for family, exposures, adjust in _exposure_sets(cfg):
        block = []
        for role, label, col in exposures:
            values = _num(table, col)
            res = mann_whitney(values[group == 1], values[group == 0],
                               st.bootstrap_resamples, st.seed, st.min_n)
            block.append(_row(q, role, "DO present vs DO absent", label, res))
        rows += _holm_rows(block, f"{q} | {family}") if adjust else _single(block)
    return rows


def symptom_severity(table: pd.DataFrame, cfg: Config) -> list[dict]:
    """RQ7: each measure against NBSS (primary) and the bladder diary (secondary)."""
    st, q = cfg.stats, "rq7_symptom_severity"
    rows = []
    for outcome, outcome_label, outcome_role in SYMPTOM_OUTCOMES:
        if outcome not in table.columns:
            continue
        y = _num(table, outcome)
        for family, exposures, adjust in _exposure_sets(cfg):
            block = []
            for role, label, col in exposures:
                res = spearman(_num(table, col), y, st.bootstrap_resamples, st.seed, st.min_n)
                # primary only when both sides are
                both = "primary" if role == outcome_role == "primary" else (
                    "exploratory" if role == "exploratory" else "secondary")
                block.append(_row(q, both, label, outcome_label, res))
            rows += _holm_rows(block, f"{q} | {family} | {outcome_label}") if adjust else _single(block)
    return rows


def scanner_note(table: pd.DataFrame, a: str, b: str) -> str:
    """A warning when two cohorts were scanned at different field strengths."""
    if "scanner_field_t" not in table.columns:
        return ("scanner field strength not given; check that both cohorts were scanned "
                "on the same scanner" if HEALTHY in (a, b) else "")
    fields = {}
    for cohort in (a, b):
        values = _num(table[in_cohort(table, cohort)], "scanner_field_t").dropna().unique()
        fields[cohort] = sorted(float(v) for v in values)
    if fields[a] and fields[b] and fields[a] != fields[b]:
        fa = "/".join(f"{v:g}T" for v in fields[a])
        fb = "/".join(f"{v:g}T" for v in fields[b])
        return (f"confounded by scanner: {COHORT_NAMES[a]} {fa}, {COHORT_NAMES[b]} {fb}. A difference "
                "here cannot be told apart from a difference between scanners")
    return ""


def cohorts(table: pd.DataFrame, cfg: Config) -> list[dict]:
    """RQ8: women in each cohort, at equal age. MS against iOAB is the primary contrast."""
    st, q = cfg.stats, "rq8_cohorts"
    rows = []
    if not {"cohort", "sex", "age"} <= set(table.columns):
        return rows
    w = table[women(table)]
    age = _num(w, "age")
    cohort = w["cohort"].astype("string").str.lower()
    contrasts = [(IOAB, "primary"), (HEALTHY, "secondary")]
    measures = [("tract FA", tract_integrity(cfg, "fa"), True), ("tract MD", tract_integrity(cfg, "md"), True),
                ("whole brain", whole_brain(), False)]
    for family, exposures, adjust in measures:
        omni = []
        for role, label, col in exposures:
            res = omnibus(_num(w, col), cohort.where(cohort.isin([MS, IOAB, HEALTHY])), age, st.min_n)
            omni.append(_row(q, role, "all cohorts, at equal age", label, res))
        rows += _holm_rows(omni, f"{q} | omnibus | {family}") if adjust else _single(omni)
        for other, contrast_role in contrasts:
            note = scanner_note(table, MS, other)
            group = pd.Series(np.nan, index=w.index)
            group[cohort.eq(MS).fillna(False)] = 1.0
            group[cohort.eq(other).fillna(False)] = 0.0
            block = []
            for role, label, col in exposures:
                res = adjusted_difference(_num(w, col), group, age, st.bootstrap_resamples, st.seed, st.min_n)
                final_role = role if contrast_role == "primary" else (
                    "exploratory" if role == "exploratory" else "secondary")
                block.append(_row(q, final_role, f"MSBladder vs {COHORT_NAMES[other]}, at equal age",
                                  label, res, note=note))
            rows += (_holm_rows(block, f"{q} | MSBladder vs {COHORT_NAMES[other]} | {family}")
                     if adjust else _single(block))
    return rows


COLUMNS = ["question", "role", "exposure", "outcome", "state", "analysis", "connection", "test",
           "n", "n_group1", "n_group0", "estimate_name", "estimate", "ci_low", "ci_high",
           "shift", "shift_ci_low", "shift_ci_high", "std_effect", "statistic",
           "p", "p_rank", "q", "p_holm", "p_adjustment", "family", "status", "note"]


def run_analyses(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Every enabled test, one row each. Tests that cannot run are kept, marked skipped."""
    rows: list[dict] = []
    on = cfg.analyses
    ms = table[in_cohort(table, MS)]
    if on.rq1_total_burden_fc:
        rows += fc_block(ms, cfg, "rq1_total_burden_fc", lesion_burden(cfg))
    if on.rq2_tract_lesion_fc:
        rows += fc_block(ms, cfg, "rq2_tract_lesion_fc", tract_lesion(cfg))
    if on.rq3_tract_integrity_fc:
        rows += fc_block(ms, cfg, "rq3_tract_integrity_fc",
                         tract_integrity(cfg, "fa") + tract_integrity(cfg, "md"))
    if on.rq4_whole_brain_fc:
        rows += fc_block(ms, cfg, "rq4_whole_brain_fc", whole_brain())
    if on.rq5_lesion_vs_integrity:
        rows += lesion_vs_integrity(ms, cfg)
    if on.rq6_detrusor_overactivity and "do_present" in ms.columns:
        rows += detrusor_overactivity(ms, cfg)
    if on.rq7_symptom_severity:
        rows += symptom_severity(ms, cfg)
    if on.rq8_cohorts:
        rows += cohorts(table, cfg)
    frame = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in frame.columns:
            frame[c] = np.nan
    return frame[COLUMNS]

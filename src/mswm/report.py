"""The shareable group summary: counts, descriptives and test results, no subject rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mswm import stats
from mswm.config import Config
from mswm.schemas import ANALYSIS_LABELS, COHORT_NAMES, COHORTS, MS

SYNTHETIC_COLUMN = "is_synthetic"
SYNTHETIC_BANNER = (
    "**SYNTHETIC DATA. The subjects behind this summary were stitched together from public scans "
    "(Open MS lesions, OpenNeuro diffusion), with made-up clinical and FC tables and lesion effects "
    "planted on purpose, to test the pipeline end to end. Nothing below is a finding.**"
)
QC_COLUMNS = ["reg_similarity", "flair_t1_overlap", "head_scale", "fa_reg_similarity",
              "motion_mean_mm", "motion_max_mm", "skeleton_coverage_pct"]


def is_synthetic(table: pd.DataFrame, cfg: Config) -> bool:
    if cfg.synthetic:
        return True
    if SYNTHETIC_COLUMN not in table.columns:
        return False
    return bool((pd.to_numeric(table[SYNTHETIC_COLUMN], errors="coerce") == 1).any())


def imaging_columns(table: pd.DataFrame, cfg: Config) -> list[str]:
    cols = ["lesion_volume_ml", "lesion_volume_adj_ml", "lesion_count", "black_hole_volume_adj_ml"]
    cols += [f"lesion_{t}_adj_ml" for t in cfg.tracts.tested]
    cols += [f"fa_{t}" for t in cfg.tracts.tested] + [f"md_{t}" for t in cfg.tracts.tested]
    cols += ["fa_wholebrain", "md_wholebrain"]
    return [c for c in cols if c in table.columns]


def clinical_columns(table: pd.DataFrame) -> list[str]:
    cols = ["age", "scanner_field_t"] + [name for name, _, _ in stats.SYMPTOM_OUTCOMES]
    return [c for c in cols if c in table.columns]


def group_masks(table: pd.DataFrame) -> dict[str, pd.Series]:
    """The groups the summary describes, each as a true/false column over the subject table."""
    masks = {"all": pd.Series(True, index=table.index)}
    for c in COHORTS:
        masks[COHORT_NAMES[c]] = stats.in_cohort(table, c)
    if {"sex", "cohort"} <= set(table.columns):
        for c in COHORTS:
            masks[f"women, {COHORT_NAMES[c]}"] = stats.in_cohort(table, c) & stats.women(table)
    if "do_present" in table.columns:
        do = pd.to_numeric(table["do_present"], errors="coerce")
        ms = stats.in_cohort(table, MS)
        masks["DO present"], masks["DO absent"] = ms & (do == 1), ms & (do == 0)
    return {k: v for k, v in masks.items() if v.any() or k == "all"}


def descriptives(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    min_n = cfg.report.min_cell_n
    imaging = imaging_columns(table, cfg)
    clinical = clinical_columns(table)
    qc = [c for c in QC_COLUMNS if c in table.columns]
    rows = []
    for group, mask in group_masks(table).items():
        cols = imaging + qc if group == "all" else imaging + clinical
        frame = table[mask]
        for col in cols:
            values = pd.to_numeric(frame[col], errors="coerce")
            rows.append({"group": group, "variable": col, **stats.describe(values, min_n)})
    return pd.DataFrame(rows)


def _fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    # three significant figures, written out in full: 1183, not 1.18e+03
    if abs(value) >= 10 ** digits:
        return f"{value:.0f}"
    return f"{value:.{digits}g}"


def _p(value) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _int(value) -> str:
    return _fmt(int(value)) if value is not None and np.isfinite(value) else ""


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


DESCRIBE_HEADER = ["Variable", "n", "Mean ± SD", "Median (IQR)"]


def _describe_rows(desc: pd.DataFrame, group: str, variables: list[str]) -> list[list[str]]:
    rows = []
    for var in variables:
        hit = desc[(desc["group"] == group) & (desc["variable"] == var)]
        if hit.empty or hit.iloc[0]["n"] == 0:
            continue
        d = hit.iloc[0]
        if d["suppressed"]:
            rows.append([var, _fmt(int(d["n"])), "withheld", ""])
        else:
            rows.append([var, _fmt(int(d["n"])), f"{_fmt(d['mean'])} ± {_fmt(d['sd'])}",
                         f"{_fmt(d['median'])} ({_fmt(d['q1'])} to {_fmt(d['q3'])})"])
    return rows


def _estimate(r) -> str:
    if r.status != "ok":
        return r.status
    return f"{_fmt(r.estimate)} ({_fmt(r.ci_low)} to {_fmt(r.ci_high)})"


def _adjusted(r) -> str:
    if r.p_adjustment == "holm across tracts":
        return _p(r.p_holm)
    if isinstance(r.p_adjustment, str) and r.p_adjustment.startswith("fdr"):
        return _p(r.q)
    return ""


def fc_section(tests: pd.DataFrame, alpha: float) -> list[str]:
    lines = _table(
        ["Exposure", "Role", "State", "Analysis", "Connections tested", f"q < {alpha:g}", "Smallest q"],
        [[exposure, fam["role"].iloc[0], state, ANALYSIS_LABELS.get(analysis, analysis),
          _fmt(int(fam["status"].eq("ok").sum())), _fmt(int((fam["q"] < alpha).sum())), _p(fam["q"].min())]
         for (exposure, state, analysis), fam in tests.groupby(["exposure", "state", "analysis"], sort=False)],
    )
    hits = tests[tests["q"] < alpha].sort_values("q")
    shown, caption = hits.head(40), f"Connections with q < {alpha:g}:"
    if hits.empty:
        shown = tests[tests["status"] == "ok"].nsmallest(5, "p")
        caption = (f"No connection reached q < {alpha:g}. For orientation only, the five smallest "
                   "p-values (none is a finding):")
    if not shown.empty:
        lines += ["", caption, ""]
        lines += _table(
            ["Exposure", "State", "Analysis", "Connection", "n", "rho (95% CI)", "p", "q"],
            [[r.exposure, r.state, ANALYSIS_LABELS.get(r.analysis, r.analysis), r.connection,
              _int(r.n), _estimate(r), _p(r.p), _p(r.q)] for r in shown.itertuples()],
        )
    return lines


def corr_section(tests: pd.DataFrame) -> list[str]:
    return _table(
        ["Exposure", "Outcome", "Role", "n", "rho (95% CI)", "p", "p adjusted"],
        [[r.exposure, r.outcome, r.role, _int(r.n), _estimate(r), _p(r.p), _adjusted(r)]
         for r in tests.itertuples()],
    )


def group_section(tests: pd.DataFrame) -> list[str]:
    return _table(
        ["Measure", "Role", "n (DO / no DO)", "Rank-biserial r (95% CI)", "Median shift (95% CI)", "p",
         "p adjusted"],
        [[r.outcome, r.role, f"{_int(r.n_group1)} / {_int(r.n_group0)}", _estimate(r),
          f"{_fmt(r.shift)} ({_fmt(r.shift_ci_low)} to {_fmt(r.shift_ci_high)})" if r.status == "ok" else "",
          _p(r.p), _adjusted(r)] for r in tests.itertuples()],
    )


def cohort_section(tests: pd.DataFrame) -> list[str]:
    lines = []
    omni = tests[tests["test"] == "linear_model_omnibus"]
    if not omni.empty:
        lines += ["Do the cohorts differ at all, at equal age (F test of the cohort terms):", ""]
        lines += _table(["Measure", "Role", "n", "F", "p", "p adjusted", "p (rank check)"],
                        [[r.outcome, r.role, _int(r.n), _fmt(r.estimate) if r.status == "ok" else r.status,
                          _p(r.p), _adjusted(r), _p(r.p_rank)] for r in omni.itertuples()])
    for exposure, block in tests[tests["test"] == "linear_model"].groupby("exposure", sort=False):
        lines += ["", f"{exposure}:", ""]
        notes = [n for n in block["note"].dropna().unique() if n]
        if notes:
            lines += [f"> **{notes[0]}**", ""]
        lines += _table(["Measure", "Role", "n (MSBladder / other)", "Difference at equal age (95% CI)",
                         "Standardized", "p", "p adjusted", "p (rank check)"],
                        [[r.outcome, r.role, f"{_int(r.n_group1)} / {_int(r.n_group0)}", _estimate(r),
                          _fmt(r.std_effect), _p(r.p), _adjusted(r), _p(r.p_rank)] for r in block.itertuples()])
    return lines


def tbss_section(tests: pd.DataFrame, alpha: float) -> list[str]:
    block = tests[tests["test"] == "tbss_tfce"]
    if block.empty:
        return []
    return ["", "Voxelwise, on the white matter skeleton (TBSS, TFCE, corrected across the skeleton):", ""] + _table(
        ["Design", "Map", "Role", "n", f"Voxels with p_FWE < {alpha:g}", "Smallest p_FWE"],
        [[r.exposure, r.outcome, r.role, _int(r.n),
          _int(r.estimate) if r.status == "ok" else r.status, _p(r.p)] for r in block.itertuples()])


NOTES = {
    "rq5_lesion_vs_integrity": (
        "Tract FA includes the lesion voxels themselves, so part of any link is built in. The "
        "normal-appearing rows leave lesion voxels (and a one-voxel rim) out and test whether lesions go "
        "with lower FA in the rest of the tract."),
    "rq6_detrusor_overactivity": (
        "A positive rank-biserial r or shift means higher values with DO. Lesion volumes are in mL, "
        "adjusted for head size."),
    "rq8_cohorts": (
        "Women only. The difference is MSBladder minus the other cohort at the same age, from a linear model "
        "fitted to those two cohorts. A negative difference in FA, or a positive one in MD, means lower "
        "integrity in MSBladder. The rank check is Quade's rank analysis of covariance."),
}


def markdown(table: pd.DataFrame, tests: pd.DataFrame, desc: pd.DataFrame, cfg: Config, manifest: dict) -> str:
    counts, alpha = manifest["counts"], cfg.stats.alpha
    kept = (f"voxels with FA of at least {cfg.tracts.min_fa:g}" if cfg.tracts.min_fa > 0
            else "every voxel inside the brain")
    lines = [
        "# Group summary", "",
        *([SYNTHETIC_BANNER, ""] if is_synthetic(table, cfg) else []),
        "Group-level results only. This file holds no subject IDs and no per-subject values, so it can be",
        "shared. How to read each number: `docs/interpreting-results.md`.", "",
        f"- Subjects: {counts['subjects']}. With T1 and FLAIR: {counts['with_lesion_scans']}. "
        f"With diffusion: {counts['with_dwi']}." + (f" Partly or wholly failed: {counts['failed']}." if counts["failed"] else ""),
        "- " + ". ".join(f"{COHORT_NAMES[c]}: {counts[c]}" for c in COHORTS)
        + f". With clinical data: {counts['with_clinical']}. With FC: {counts['with_fc']}.",
        f"- Registration QC failures: anatomy {counts['registration_qc_failed']}, "
        f"diffusion {counts['fa_registration_qc_failed']}. Their tract values are left blank.",
        "- Lesions are segmented on the T2 FLAIR. Lesion volumes are in mL, adjusted for head size. Black holes are",
        "  lesion voxels at or below the median cortical grey matter signal on the T1.",
        f"- FA has no unit and runs from 0 to 1. MD is in 10⁻³ mm²/s. A tract's value is the mean over {kept},",
        "  left and right together. Whole-brain values are the mean over the white matter skeleton.",
        "- FA is the primary integrity measure. MD is exploratory throughout.",
        "- RQ1 to RQ4: Benjamini-Hochberg q across connections within one exposure, bladder state and FC analysis.",
        "  RQ5 to RQ8: Holm-adjusted p across the six tracts within one measure. Other p-values are unadjusted.",
        "- RQ1 to RQ7 use the MSBladder cohort only. RQ8 compares women across cohorts.",
        f"- Group statistics are withheld for groups smaller than {cfg.report.min_cell_n}.",
        f"- mswm {manifest['versions']['mswm']}, config {manifest['config_digest']}, finished {manifest['finished']}.",
        "", "## Cohort", "",
    ]
    imaging = imaging_columns(table, cfg)
    lines += _table(DESCRIBE_HEADER, _describe_rows(desc, "all", imaging + QC_COLUMNS))
    for c in COHORTS:
        rows = _describe_rows(desc, COHORT_NAMES[c], imaging + clinical_columns(table))
        if rows:
            lines += ["", f"{COHORT_NAMES[c]}:", ""] + _table(DESCRIBE_HEADER, rows)
    lines.append("")
    for question, title in stats.QUESTIONS.items():
        block = tests[tests["question"] == question]
        if block.empty:
            continue
        lines += [f"## {title}", ""]
        plain = block[block["test"] != "tbss_tfce"]
        if question.endswith("_fc"):
            lines += fc_section(plain, alpha)
        elif question == "rq6_detrusor_overactivity":
            lines += group_section(plain)
        elif question == "rq8_cohorts":
            lines += cohort_section(plain)
        else:
            lines += corr_section(plain)
        lines += tbss_section(block, alpha)
        if question in NOTES:
            lines += ["", NOTES[question]]
        skipped = int(block["status"].ne("ok").sum())
        if skipped:
            lines += ["", f"{skipped} test(s) could not be run (too few subjects or no variation) and are "
                          "listed as skipped in the csv."]
        lines.append("")
    lines += ["Every test, including all FC connections, is in `group_summary.csv`. Descriptives for every "
              "variable are in `descriptives.csv`. Voxelwise maps are in `tbss/`.", ""]
    return "\n".join(lines)


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


def write(table: pd.DataFrame, tests: pd.DataFrame, cfg: Config, manifest: dict) -> list[Path]:
    """Write the shareable files. Returns their paths."""
    out = cfg.paths.shareable_dir
    out.mkdir(parents=True, exist_ok=True)
    desc = descriptives(table, cfg)
    paths = [out / "group_summary.md", out / "group_summary.csv", out / "descriptives.csv",
             out / "group_summary.json"]
    paths[0].write_text(markdown(table, tests, desc, cfg, manifest), encoding="utf-8")
    tests.to_csv(paths[1], index=False)
    desc.to_csv(paths[2], index=False)
    paths[3].write_text(json.dumps(
        {"synthetic": is_synthetic(table, cfg), "run": manifest, "questions": stats.QUESTIONS,
         "tracts": list(cfg.tracts.tested), "descriptives": _records(desc), "tests": _records(tests)},
        indent=1, default=str), encoding="utf-8")
    return paths

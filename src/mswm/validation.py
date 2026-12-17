"""Checks against public data: lesions against expert masks, and FA and MD against what is known.

Lesions: MindGlide on the FLAIR of every Open MS patient, compared voxel by voxel and
lesion by lesion with the consensus mask of three raters. Nothing is tuned on these.

Diffusion: FA and MD in each tract for the untouched OpenNeuro scans of healthy
adults, beside the range the JHU atlas papers and later normative work report.

Synthetic: for each planted effect, whether the pipeline found it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mswm import lesions, public, space
from mswm.config import Config


def overlap(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Voxel-wise agreement of two binary masks. Dice is missing when both are empty."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    tp = int((pred & ref).sum())
    n_pred, n_ref = int(pred.sum()), int(ref.sum())
    return {"dice": 2 * tp / (n_pred + n_ref) if n_pred + n_ref else np.nan,
            "sensitivity": tp / n_ref if n_ref else np.nan,
            "precision": tp / n_pred if n_pred else np.nan}


def lesion_detection(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Lesion-wise: a reference lesion is found if any predicted voxel touches it."""
    from scipy import ndimage

    structure = np.ones((3, 3, 3), dtype=bool)
    ref_lab, n_ref = ndimage.label(ref, structure=structure)
    pred_lab, n_pred = ndimage.label(pred, structure=structure)
    found = len(np.setdiff1d(np.unique(ref_lab[pred.astype(bool)]), [0]))
    true_pred = len(np.setdiff1d(np.unique(pred_lab[ref.astype(bool)]), [0]))
    return {"ref_lesions": int(n_ref), "pred_lesions": int(n_pred),
            "lesion_sensitivity": found / n_ref if n_ref else np.nan,
            "lesion_precision": true_pred / n_pred if n_pred else np.nan}


def compare_lesions(cfg: Config, sid: str, reference: Path) -> dict:
    import nibabel as nib

    pred_img = nib.load(str(space.anat_dir(cfg, sid) / lesions.LESION_FILE))
    ref_img = nib.load(str(reference))
    if not lesions.same_voxel_grid(pred_img, ref_img):
        raise ValueError(f"{sid}: the prediction and the reference are not on the same grid")
    pred = np.asarray(pred_img.dataobj) > 0
    ref = np.asarray(ref_img.dataobj) > 0.5
    voxel_ml = float(abs(np.linalg.det(pred_img.affine[:3, :3]))) / 1000
    row = {"subject_id": sid, "pred_volume_ml": float(pred.sum() * voxel_ml),
           "ref_volume_ml": float(ref.sum() * voxel_ml)}
    row.update(overlap(pred, ref))
    row.update(lesion_detection(pred, ref))
    return row


def summarise_lesions(rows: pd.DataFrame) -> dict:
    from scipy import stats as sps

    pred, ref = rows["pred_volume_ml"].to_numpy(), rows["ref_volume_ml"].to_numpy()
    out = {"n": int(len(rows))}
    for col in ("dice", "sensitivity", "precision", "lesion_sensitivity", "lesion_precision"):
        v = rows[col].dropna()
        out[col] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "median": float(v.median()),
                    "q1": float(v.quantile(0.25)), "q3": float(v.quantile(0.75))}
    diff = pred - ref
    out["volume"] = {
        "pearson_r": float(sps.pearsonr(pred, ref).statistic),
        "spearman_rho": float(sps.spearmanr(pred, ref).statistic),
        "pred_mean_ml": float(pred.mean()), "ref_mean_ml": float(ref.mean()),
        "bias_ml": float(diff.mean()), "loa_low_ml": float(diff.mean() - 1.96 * diff.std(ddof=1)),
        "loa_high_ml": float(diff.mean() + 1.96 * diff.std(ddof=1)),
    }
    return out


def lesion_figure(rows: pd.DataFrame, summary: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred, ref = rows["pred_volume_ml"], rows["ref_volume_ml"]
    vol = summary["volume"]
    ink, accent = "#2a2f36", "#c2410c"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=ink, labelsize=9)
    ax = axes[0]
    top = max(pred.max(), ref.max()) * 1.05
    ax.plot([0, top], [0, top], color="0.7", lw=1, ls="--")
    ax.scatter(ref, pred, s=22, color=accent)
    ax.set(xlabel="expert consensus volume (mL)", ylabel="MindGlide on FLAIR (mL)", xlim=(0, top), ylim=(0, top))
    ax.set_title(f"Lesion volume, r = {vol['pearson_r']:.2f}", color=ink, fontsize=10, loc="left")
    ax = axes[1]
    ax.scatter((pred + ref) / 2, pred - ref, s=22, color=accent)
    for y, style in ((vol["bias_ml"], "-"), (vol["loa_low_ml"], "--"), (vol["loa_high_ml"], "--")):
        ax.axhline(y, color="0.5", lw=1, ls=style)
    ax.set(xlabel="mean of the two volumes (mL)", ylabel="MindGlide minus expert (mL)")
    ax.set_title(f"Bland-Altman, bias {vol['bias_ml']:+.1f} mL", color=ink, fontsize=10, loc="left")
    ax = axes[2]
    ax.hist(rows["dice"].dropna(), bins=np.linspace(0, 1, 21), color=accent)
    ax.set(xlabel="Dice", ylabel="patients", xlim=(0, 1))
    ax.set_title(f"Dice, median {summary['dice']['median']:.2f}", color=ink, fontsize=10, loc="left")
    fig.tight_layout()
    path = out / "openms_lesions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def lesion_report(summary: dict) -> str:
    def cell(key):
        s = summary[key]
        return f"{s['mean']:.2f} ± {s['sd']:.2f} | {s['median']:.2f} ({s['q1']:.2f} to {s['q3']:.2f})"

    vol = summary["volume"]
    return "\n".join([
        "# Lesions: MindGlide on FLAIR against expert masks (Open MS)", "",
        f"{summary['n']} patients, raw 3D FLAIR. The reference is the consensus of three raters. Nothing was tuned",
        "on these data. The earlier pipeline, which segmented the T1 alone, reached a Dice of 0.33 on the same patients.",
        "", "| Measure | Mean ± SD | Median (IQR) |", "|---|---|---|",
        f"| Dice (voxels) | {cell('dice')} |",
        f"| Sensitivity (voxels) | {cell('sensitivity')} |",
        f"| Precision (voxels) | {cell('precision')} |",
        f"| Sensitivity (lesions) | {cell('lesion_sensitivity')} |",
        f"| Precision (lesions) | {cell('lesion_precision')} |",
        "", "| Lesion volume | Value |", "|---|---|",
        f"| Pearson r | {vol['pearson_r']:.3f} |",
        f"| Spearman rho | {vol['spearman_rho']:.3f} |",
        f"| Mean volume, MindGlide / expert | {vol['pred_mean_ml']:.1f} / {vol['ref_mean_ml']:.1f} mL |",
        f"| Bias (MindGlide minus expert) | {vol['bias_ml']:+.1f} mL |",
        f"| 95% limits of agreement | {vol['loa_low_ml']:+.1f} to {vol['loa_high_ml']:+.1f} mL |",
        "", "A reference lesion counts as found when any predicted voxel touches it. Lesion-wise precision is the",
        "share of predicted lesions that touch a reference lesion.", "",
        f"Data: {public.OPENMS_CITATION}", "",
    ])


def validate_lesions(cfg: Config, openms_dir: Path, ids: list[str], out: Path, log=print) -> dict:
    rows = []
    for sid in ids:
        try:
            rows.append(compare_lesions(cfg, sid, openms_dir / sid / "consensus_gt.nii.gz"))
        except (OSError, ValueError) as exc:
            log(f"  note: {sid} not compared: {exc}")
    table = pd.DataFrame(rows)
    summary = summarise_lesions(table)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "openms_per_patient.csv", index=False)
    (out / "openms_lesions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "openms_lesions.md").write_text(lesion_report(summary), encoding="utf-8")
    lesion_figure(table, summary, out)
    log(f"lesions   Dice median {summary['dice']['median']:.2f}, volume r {summary['volume']['pearson_r']:.2f}")
    return summary


# what healthy adults show in these tracts at b = 1000 with a WLS tensor, FA at 0.2 and above.
# broad ranges, from the JHU atlas papers (Wakana 2007, Mori 2008) and later normative work,
# meant to catch a broken pipeline, not to grade a good one
EXPECTED_FA = {"ATR": (0.38, 0.55), "SLF": (0.40, 0.58), "CC": (0.55, 0.78), "CR": (0.40, 0.58),
               "IC": (0.52, 0.72), "Brainstem": (0.45, 0.70)}
EXPECTED_MD = (0.65, 0.95)


def validate_dti(table: pd.DataFrame, cfg: Config, out: Path, log=print) -> pd.DataFrame:
    """Tract FA and MD of untouched healthy scans against the expected ranges."""
    healthy = table[table["cohort"].isin(["ioab", "healthy"])] if "cohort" in table else table
    rows = []
    for t in cfg.tracts.tested:
        fa = pd.to_numeric(healthy.get(f"fa_{t}"), errors="coerce").dropna()
        md = pd.to_numeric(healthy.get(f"md_{t}"), errors="coerce").dropna()
        lo, hi = EXPECTED_FA.get(t, (0, 1))
        rows.append({"tract": t, "n": len(fa), "fa_mean": fa.mean(), "fa_sd": fa.std(ddof=1),
                     "fa_expected": f"{lo:g} to {hi:g}", "fa_in_range": bool(lo <= fa.mean() <= hi),
                     "md_mean": md.mean(), "md_sd": md.std(ddof=1),
                     "md_in_range": bool(EXPECTED_MD[0] <= md.mean() <= EXPECTED_MD[1])})
    frame = pd.DataFrame(rows)
    lines = ["# Diffusion: tract FA and MD in untouched healthy scans (OpenNeuro)", "",
             f"{int(frame['n'].max()) if len(frame) else 0} scans of healthy adults, processed exactly as patient scans are.",
             "The expected ranges are broad and only there to catch a pipeline that is clearly wrong.", "",
             "| Tract | n | FA mean ± SD | Expected FA | MD mean ± SD (10⁻³ mm²/s) |", "|---|---|---|---|---|"]
    for r in frame.itertuples():
        lines.append(f"| {r.tract} | {r.n} | {r.fa_mean:.3f} ± {r.fa_sd:.3f} {'' if r.fa_in_range else '(outside)'} | "
                     f"{r.fa_expected} | {r.md_mean:.3f} ± {r.md_sd:.3f} |")
    for key in ("motion_mean_mm", "fa_reg_similarity", "skeleton_coverage_pct"):
        if key in healthy:
            v = pd.to_numeric(healthy[key], errors="coerce").dropna()
            lines.append(f"\n{key}: median {v.median():.3f}, range {v.min():.3f} to {v.max():.3f}")
    lines += ["", "Data: " + " ".join(spec["citation"] for spec in public.DWI_SETS.values()), ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "dti_healthy.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"dti       {int(frame['fa_in_range'].sum())} of {len(frame)} tracts inside the expected FA range")
    return frame


def recovery_report(found: pd.DataFrame, out: Path) -> str:
    lines = ["# SYNTHETIC: were the planted effects found?", "",
             "Each row is an effect written into the synthetic data on purpose. Found means the right sign and an",
             "adjusted p below alpha (FDR q for FC, Holm for tract families, unadjusted otherwise).", "",
             "| Question | Exposure | Outcome | Planted | Estimate | p | p adjusted | Found |",
             "|---|---|---|---|---|---|---|---|"]
    for r in found.to_dict("records"):
        est = r.get("estimate")
        lines.append(f"| {r['question']} | {r['exposure']} | {r['outcome']} | {r['direction']} | "
                     f"{'' if est is None or pd.isna(est) else f'{est:.3f}'} | {_p(r.get('p'))} | "
                     f"{_p(r.get('p_adjusted'))} | {r['found']} |")
    text = "\n".join(lines) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "synthetic_recovery.md").write_text(text, encoding="utf-8")
    return text


def _p(v) -> str:
    if v is None or pd.isna(v):
        return ""
    return "<0.001" if v < 0.001 else f"{v:.3f}"

"""A synthetic cohort, stitched together from public scans, to run the whole pipeline end to end.

No public dataset has MS lesions with expert masks, diffusion and bladder-state fMRI
in the same people, so the demo builds its subjects:

    MSBladder   an Open MS patient's FLAIR and T1, paired with a healthy adult's diffusion
                scan from OpenNeuro. The patient's expert lesion mask is carried into that
                diffusion scan through the template, and inside it the tensor is changed
                (radial diffusivity up 90%, axial 10%) and the signal written again with
                matched noise. Lesion load and FA in a tract are then linked the way RQ5
                asks about, through the pipeline's own measurements.
    iOAB        an untouched OpenNeuro diffusion scan.
    Healthy     an untouched OpenNeuro diffusion scan, recorded as 7 T.

The clinical and FC tables are made up, with a few effects planted on purpose and
everything else random. Every output is stamped SYNTHETIC, and it all lives under
the demo folder, away from outputs/ where real runs go.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mswm import config as config_mod
from mswm import dwi, inputs, public, space, tracts
from mswm.config import Config
from mswm.schemas import HEALTHY, IOAB, MS, YEO7_NETWORKS

SIZES = {MS: 20, IOAB: 10, HEALTHY: 8}
PREFIX = {MS: "syn-ms", IOAB: "syn-ioab", HEALTHY: "syn-hc"}
RADIAL_UP, AXIAL_UP = 1.9, 1.1
ROIS = [f"roi{i:02d}" for i in range(1, 20)]
SEEDS = {"seed_SMA": ["PAG", "insula_R", "dACC", "mPFC", "thalamus_L", "thalamus_R"],
         "seed_mPFC": ["PAG", "insula_R", "dACC", "SMA", "thalamus_L", "thalamus_R"]}
# the effects planted in the made-up tables. the demo reports whether each one was found
PLANTED = [
    {"question": "rq7_symptom_severity", "exposure": "Total lesion volume", "outcome": "NBSS total",
     "direction": "+"},
    {"question": "rq2_tract_lesion_fc", "exposure": "ATR lesion volume",
     "outcome": "FC full, ROI-to-ROI: roi03__roi07", "direction": "-"},
    {"question": "rq1_total_burden_fc", "exposure": "Total lesion volume",
     "outcome": "FC change, Yeo7 network: Default", "direction": "+"},
    {"question": "rq6_detrusor_overactivity", "exposure": "DO present vs DO absent",
     "outcome": "CR lesion volume", "direction": "+"},
    {"question": "rq5_lesion_vs_integrity", "exposure": "CR lesion volume", "outcome": "CR FA",
     "direction": "-"},
    {"question": "rq8_cohorts", "exposure": "MSBladder vs iOAB, at equal age", "outcome": "Whole-brain FA",
     "direction": "-"},
]


@dataclass
class Layout:
    root: Path

    @property
    def openms(self) -> Path:
        return self.root / "public" / "openms"

    @property
    def dwi(self) -> Path:
        return self.root / "public" / "dwi"

    @property
    def sources(self) -> Path:
        """Where the public scans themselves are processed: validation, and the planting transforms."""
        return self.root / "sources"

    @property
    def scans(self) -> Path:
        return self.root / "synthetic" / "scans"

    @property
    def clinical(self) -> Path:
        return self.root / "synthetic" / "clinical.csv"

    @property
    def fc(self) -> Path:
        return self.root / "synthetic" / "fc.csv"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def validation(self) -> Path:
        return self.root / "validation"


def source_config(base: Config, layout: Layout) -> Config:
    """The settings the public scans are processed with: the study's, with the paths moved."""
    data = base.as_dict()
    data["paths"] = {"scans_dir": str(layout.openms), "clinical_csv": str(layout.clinical),
                     "fc_csv": str(layout.fc), "output_dir": str(layout.sources),
                     "cache_dir": str(base.paths.cache_dir)}
    data["tbss"]["enabled"] = False
    return config_mod.from_dict(data)


def synthetic_config(base: Config, layout: Layout) -> Config:
    data = base.as_dict()
    data["paths"] = {"scans_dir": str(layout.scans), "clinical_csv": str(layout.clinical),
                     "fc_csv": str(layout.fc), "output_dir": str(layout.outputs),
                     "cache_dir": str(base.paths.cache_dir)}
    cfg = config_mod.from_dict(data)
    cfg.synthetic = True
    return cfg


def assignments(openms_ids: list[str], dwi_ids: list[str]) -> pd.DataFrame:
    """Which public scans make up each synthetic subject."""
    rows, d = [], iter(dwi_ids)
    for cohort, n in SIZES.items():
        for i in range(n):
            rows.append({"subject_id": f"{PREFIX[cohort]}{i + 1:02d}", "cohort": cohort,
                         "openms": openms_ids[i] if cohort == MS else None, "dwi": next(d)})
    return pd.DataFrame(rows)


def _link(src: Path, dst: Path) -> None:
    """Hard link when the drive allows it, so the demo does not hold every scan twice."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def lesion_weight_on_dwi(src_cfg: Config, openms_id: str, dwi_id: str, out: Path) -> np.ndarray:
    """The expert lesion mask of one Open MS patient, on another person's diffusion grid.

    Carried FLAIR -> T1 -> template -> diffusion in one resampling, with linear
    interpolation so the edge of a lesion becomes a partial-volume weight from 0 to 1.
    """
    import nibabel as nib

    chain = space.mni_to_fa(src_cfg, dwi_id) + space.flair_to_mni(src_cfg, openms_id)
    fa = space.dwi_dir(src_cfg, dwi_id) / dwi.FA_FILE
    space.apply(chain, fa, src_cfg.paths.scans_dir / openms_id / "consensus_gt.nii.gz", out, "linear")
    return np.clip(np.asarray(nib.load(str(out)).dataobj, dtype=np.float32), 0, 1)


def plant(data: np.ndarray, bvals: np.ndarray, bvecs: np.ndarray, weight: np.ndarray, seed: int,
          b0_threshold: float = 50.0) -> np.ndarray:
    """Write lesions into a diffusion series: the same voxels, a damaged tensor, matched noise.

    Inside the weight, the tensor fitted to the original signal has its radial
    diffusivities raised by RADIAL_UP and its axial one by AXIAL_UP, which lowers FA
    by about a third and raises MD, much as in a chronic MS lesion. The signal that
    tensor predicts gets Gaussian noise at the level of the original fit's residuals,
    and is blended with the original by the weight.
    """
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel

    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=b0_threshold)
    where = weight > 0.05
    if not where.any():
        return data
    signal = data[where].astype(np.float64)
    fit = TensorModel(gtab, fit_method="WLS", return_S0_hat=True).fit(signal)
    evals = np.clip(fit.evals, 1e-5, 3e-3)
    evecs = fit.evecs
    evals = evals * np.array([AXIAL_UP, RADIAL_UP, RADIAL_UP])
    tensor = np.einsum("nij,nj,nkj->nik", evecs, evals, evecs)
    s0 = np.clip(fit.S0_hat, 1, None)
    # S = S0 exp(-b g'Dg) for every volume
    g = gtab.bvecs
    qform = np.einsum("vi,nij,vj->nv", g, tensor, g)
    lesioned = s0[:, None] * np.exp(-gtab.bvals[None, :] * qform)
    original_fit = fit.predict(gtab, S0=s0)
    sigma = float(np.median(np.abs(signal - original_fit)) * 1.4826)
    rng = np.random.default_rng(seed)
    lesioned = lesioned + rng.normal(0, sigma, size=lesioned.shape)
    w = weight[where][:, None]
    out = data.astype(np.float32).copy()
    out[where] = (1 - w) * signal + w * np.clip(lesioned, 0, None)
    return out


def build_scans(src_cfg: Config, layout: Layout, plan: pd.DataFrame, log=print) -> None:
    """Write every synthetic subject's folder: linked anatomy, planted or linked diffusion."""
    import nibabel as nib

    for r in plan.itertuples():
        folder = layout.scans / r.subject_id
        src_dwi = layout.dwi / r.dwi
        if r.cohort == MS:
            for name, target in (("FLAIR.nii.gz", "anat/FLAIR.nii.gz"), ("T1W.nii.gz", "anat/T1w.nii.gz"),
                                 ("consensus_gt.nii.gz", "anat/consensus_lesion.nii.gz")):
                _link(layout.openms / r.openms / name, folder / target)
            out = folder / "dwi" / "dwi.nii.gz"
            if not out.is_file():
                weight = lesion_weight_on_dwi(src_cfg, r.openms, r.dwi,
                                              space.dwi_dir(src_cfg, r.dwi) / f"lesion_from_{r.openms}.nii.gz")
                img = nib.load(str(src_dwi / "dwi.nii.gz"))
                bvals = np.loadtxt(src_dwi / "dwi.bval")
                bvecs = np.loadtxt(src_dwi / "dwi.bvec")
                bvecs = bvecs.T if bvecs.shape[0] == 3 else bvecs
                planted = plant(np.asarray(img.dataobj, dtype=np.float32), bvals, bvecs, weight,
                                seed=int(r.subject_id[-2:]))
                out.parent.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(np.round(planted).astype(np.int16), img.affine), str(out))
                log(f"planted   {r.subject_id}: {r.openms} lesions in {r.dwi}, "
                    f"{float((weight > 0.5).sum() * np.prod(img.header.get_zooms()[:3]) / 1000):.1f} mL")
            for suffix in (".bval", ".bvec"):
                _link(src_dwi / f"dwi{suffix}", folder / "dwi" / f"dwi{suffix}")
        else:
            for suffix in (".nii.gz", ".bval", ".bvec"):
                _link(src_dwi / f"dwi{suffix}", folder / "dwi" / f"dwi{suffix}")


def true_burden(src_cfg: Config, layout: Layout, plan: pd.DataFrame) -> pd.DataFrame:
    """The expert-mask lesion volume and tract loads behind each MS subject, to plant effects on."""
    import nibabel as nib

    rows = []
    groups = tracts.groups(src_cfg)
    for r in plan[plan["cohort"] == MS].itertuples():
        a_dir = space.anat_dir(src_cfg, r.openms)
        img = nib.load(str(layout.openms / r.openms / "consensus_gt.nii.gz"))
        mask = np.asarray(img.dataobj) > 0.5
        voxel = float(abs(np.linalg.det(img.affine[:3, :3])))
        maps = {k: np.asarray(nib.load(str(a_dir / tracts.atlas_file(k))).dataobj).astype(np.int16)
                for k in tracts.ATLAS_KEYS}
        loads = tracts.lesion_loads(maps, mask, groups, voxel, None)
        rows.append({"subject_id": r.subject_id, "true_volume_ml": mask.sum() * voxel / 1000,
                     "true_ATR_ml": loads["lesion_ATR_ml"], "true_CR_ml": loads["lesion_CR_ml"]})
    return pd.DataFrame(rows)


def _z(values) -> np.ndarray:
    v = np.log1p(np.asarray(values, dtype=float))
    return (v - v.mean()) / (v.std() or 1)


def make_tables(plan: pd.DataFrame, truth: pd.DataFrame, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Made-up clinical and FC tables with the PLANTED effects and noise everywhere else."""
    rng = np.random.default_rng(seed)
    clinical = plan[["subject_id", "cohort"]].copy()
    n = len(clinical)
    age_mean = clinical["cohort"].map({MS: 46, IOAB: 56, HEALTHY: 42})
    clinical["sex"] = "female"
    clinical.loc[clinical["subject_id"].isin(["syn-ioab09", "syn-ioab10"]), "sex"] = "male"
    clinical["age"] = np.clip(np.round(age_mean + rng.normal(0, 9, n)), 22, 78).astype(int)
    clinical["scanner_field_t"] = clinical["cohort"].map({MS: 3, IOAB: 3, HEALTHY: 7})
    ms = clinical["cohort"].eq(MS)
    t = truth.set_index("subject_id").reindex(clinical.loc[ms, "subject_id"])
    z_vol, z_atr, z_cr = _z(t["true_volume_ml"]), _z(t["true_ATR_ml"]), _z(t["true_CR_ml"])
    m = int(ms.sum())
    clinical.loc[ms, "nbss_total"] = np.clip(np.round(24 + 9 * z_vol + rng.normal(0, 5, m)), 0, 74)
    p_do = 1 / (1 + np.exp(-(0.4 + 1.6 * z_cr)))
    do = (rng.random(m) < p_do).astype(int)
    if do.sum() < 4 or (1 - do).sum() < 4:   # keep both groups big enough to compare
        do = (z_cr > np.median(z_cr)).astype(int)
    clinical.loc[ms, "do_present"] = do
    clinical.loc[ms, "diary_voids_per_day"] = np.round(np.clip(9 + rng.normal(0, 2, m), 3, None), 1)
    clinical.loc[ms, "diary_urgency_per_day"] = np.round(np.clip(3 + rng.normal(0, 1.5, m), 0, None), 1)
    clinical.loc[ms, "diary_incontinence_per_day"] = np.round(np.clip(1.5 + rng.normal(0, 1, m), 0, None), 1)
    clinical["is_synthetic"] = 1

    rows = []
    ids = clinical.loc[ms, "subject_id"].tolist()
    pairs = [(a, b) for i, a in enumerate(ROIS) for b in ROIS[i + 1:]]
    yeo = [(a, b) for i, a in enumerate(YEO7_NETWORKS) for b in YEO7_NETWORKS[i:]]
    for k, sid in enumerate(ids):
        for state in ("full", "empty"):
            for a, b in pairs:
                value = 0.22 + rng.normal(0, 0.14)
                if (a, b) == ("roi03", "roi07") and state == "full":
                    value = 0.30 - 0.16 * z_atr[k] + rng.normal(0, 0.06)
                rows.append((sid, state, "roi", a, b, value))
            for a, b in yeo:
                value = (0.45 if a == b else 0.12) + rng.normal(0, 0.1)
                if (a, b) == ("Default", "Default"):
                    base = 0.5 + rng.normal(0, 0.04)
                    value = base + (0.14 * z_vol[k] + rng.normal(0, 0.04) if state == "full" else 0)
                rows.append((sid, state, "yeo7", a, b, value))
            for seed_name, targets in SEEDS.items():
                for target in targets:
                    rows.append((sid, state, "sbc", seed_name, target, 0.18 + rng.normal(0, 0.12)))
    fc_table = pd.DataFrame(rows, columns=["subject_id", "state", "analysis", "source", "target", "fc_z"])
    fc_table["fc_z"] = fc_table["fc_z"].round(4)
    return clinical, fc_table


def recovery(tests: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Each planted effect, and what the pipeline made of it."""
    out = []
    for p in PLANTED:
        hit = tests[(tests["question"] == p["question"]) & (tests["exposure"] == p["exposure"])
                    & (tests["outcome"] == p["outcome"])]
        if hit.empty:
            out.append({**p, "found": "not tested"})
            continue
        r = hit.iloc[0]
        adjusted = r["q"] if np.isfinite(r["q"]) else (r["p_holm"] if np.isfinite(r["p_holm"]) else r["p"])
        sign_ok = (r["estimate"] < 0) if p["direction"] == "-" else (r["estimate"] > 0)
        out.append({**p, "n": r["n"], "estimate": r["estimate"], "p": r["p"], "p_adjusted": adjusted,
                    "found": "yes" if sign_ok and adjusted < alpha else "no"})
    return pd.DataFrame(out)


def attribution(plan: pd.DataFrame) -> dict[str, str]:
    out = {}
    for r in plan.itertuples():
        parts = []
        openms = r.openms if isinstance(r.openms, str) and r.openms else ""
        if openms:
            parts.append(f"FLAIR, T1 and expert lesion mask from Open MS {openms} (Lesjak et al. 2018, CC-BY)")
        parts.append(f"diffusion from {public.dwi_credit(r.dwi)}"
                     + (", with that patient's lesions planted" if openms else ""))
        body = "; ".join(parts)
        out[r.subject_id] = "SYNTHETIC subject. " + body[0].upper() + body[1:] + "."
    return out


def subjects_for_sources(layout: Layout, openms_ids: list[str], dwi_ids: list[str]) -> dict[str, inputs.Subject]:
    """The public scans as subjects, for processing them as they come."""
    out = {}
    for sid in openms_ids:
        d = layout.openms / sid
        out[sid] = inputs.Subject(sid, t1=d / "T1W.nii.gz", flair=d / "FLAIR.nii.gz",
                                  lesion_mask=d / "consensus_gt.nii.gz")
    for sid in dwi_ids:
        d = layout.dwi / sid
        out[sid] = inputs.Subject(sid, dwi=inputs.DwiScan(d / "dwi.nii.gz", d / "dwi.bval", d / "dwi.bvec"))
    return out


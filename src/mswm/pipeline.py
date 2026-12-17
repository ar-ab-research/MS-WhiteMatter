"""The whole run, start to finish: scans and tables in, group summary out.

Each subject goes through two branches, and either may be missing:

    anatomy    FLAIR lesions (MindGlide), FLAIR to T1, T1 to template, head size,
               black holes, lesion load per tract
    diffusion  motion correction, tensor fit, FA to template, FA and MD per tract
               (and in normal-appearing white matter when there are lesions), the
               skeleton projection and the whole-brain values

Then the group steps: one table, the tests for every question, the voxelwise TBSS
tests, the shareable summary, and the viewer's files.
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib import metadata

import numpy as np
import pandas as pd

from mswm import (__version__, anat, atlas, dwi, fc, icv, inputs, lesions, report, resources, schemas, space,
                  stats, tbss, tracts, viewer_export)
from mswm.config import Config
from mswm.errors import PipelineError

IMAGING_CSV = "imaging.csv"
SUBJECTS_CSV = "subjects.csv"

ACQUISITION_COLUMNS = ["n_volumes", "n_b0", "n_directions", "b_value", "n_other_volumes",
                       "acq_as_expected", "voxel_mm", "motion_mean_mm", "motion_max_mm", "brain_volume_ml"]
THREAD_SETTINGS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def anatomy(subject: inputs.Subject, cfg: Config, force: bool) -> dict:
    """Lesions, registration, head size, black holes and tract lesion load for one subject."""
    sid = subject.sid
    inputs.check_image(subject.t1, ndim=3)
    inputs.check_image(subject.flair, ndim=3)
    row = lesions.segment(sid, subject.flair, cfg, subject.lesion_mask, force=force)
    # the viewer reads the FLAIR again later, from wherever it was
    (space.anat_dir(cfg, sid) / "flair_source.txt").write_text(str(subject.flair), encoding="utf-8")
    reg = anat.register(sid, subject.t1, subject.flair, cfg, force=force)
    row.update({k: reg[k] for k in ("reg_similarity", "flair_t1_overlap", "reg_ok")})
    row["head_scale"] = reg["head_scale"] if cfg.icv.method == "affine_scaling" else np.nan
    row.update(lesions.measure_black_holes(sid, anat.bias_corrected(sid, subject.t1, cfg), subject.flair, cfg))
    row.update(tracts.lesion_subject(sid, subject.flair, cfg, None))
    lesions.write_json(sid, cfg, row)
    return row


def diffusion(subject: inputs.Subject, cfg: Config, force: bool, lesions_ready: bool) -> dict:
    """Tensor fit, registration, tract integrity and the skeleton for one subject."""
    sid = subject.sid
    inputs.check_image(subject.dwi.image, ndim=4)
    pre = dwi.preprocess_subject(sid, subject.dwi, cfg, force=force)
    row = {k: pre[k] for k in ACQUISITION_COLUMNS}
    row.update({k: v for k, v in dwi.register(sid, cfg, force=force).items()
                if k in ("fa_reg_similarity", "fa_reg_ok")})
    row.update(tracts.integrity_subject(sid, cfg, with_lesions=lesions_ready))
    row.update(tbss.project_subject(sid, cfg))
    return row


def process_subject(subject: inputs.Subject, cfg: Config, force: bool) -> tuple[dict, dict]:
    """One subject, both branches. Returns (row, errors). A failure in one branch keeps the other."""
    space.deterministic(cfg)
    row = {"subject_id": subject.sid, "has_lesion_scans": subject.has_anat, "has_dwi": subject.dwi is not None}
    errors = {}
    lesions_ready = False
    if subject.has_anat:
        try:
            row.update(anatomy(subject, cfg, force))
            lesions_ready = bool(row.get("reg_ok"))
        except PipelineError as exc:
            errors["anatomy"] = str(exc)
    if subject.dwi is not None:
        try:
            row.update(diffusion(subject, cfg, force, lesions_ready))
        except PipelineError as exc:
            errors["diffusion"] = str(exc)
    return row, errors


def _process_one(subject: inputs.Subject, cfg: Config, force: bool):
    t0 = time.time()
    try:
        row, errors = process_subject(subject, cfg, force)
    except Exception as exc:  # noqa: BLE001  one broken scan should not cost the rest of the cohort
        row, errors = {"subject_id": subject.sid}, {"unexpected": f"{type(exc).__name__}: {exc}"}
    return subject.sid, row, errors, time.time() - t0


def _process_all(subjects: dict[str, inputs.Subject], cfg: Config, force: bool, log=print):
    """Process every subject, several at a time if the machine has room. Yields as each finishes.

    Up to run.workers subjects run at once (auto: run.max_cpu_pct of the cores), and a new
    one starts only while memory stays under run.max_memory_pct.
    """
    workers = resources.worker_limit(cfg.run.workers, cfg.run.max_cpu_pct, len(subjects))
    if workers <= 1:
        for subject in subjects.values():
            yield _process_one(subject, cfg, force)
        return
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    gate = resources.MemoryGate(cfg.run.max_memory_pct)
    log(f"workers   up to {workers} at once, {gate.describe()}")
    # the cores we may use, shared between the workers for numpy and torch
    share = str(max(1, resources.cpu_budget(cfg.run.max_cpu_pct) // workers))
    before = {name: os.environ.get(name) for name in THREAD_SETTINGS}
    os.environ.update({name: share for name in THREAD_SETTINGS})
    waiting = list(subjects.values())
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=lesions.share_gpu_lock,
                                 initargs=(ctx.Lock(),)) as pool:
            running = {}    # job: when it started
            while waiting or running:
                while waiting and len(running) < workers and (not running or gate.room_for_one(list(running.values()))):
                    running[pool.submit(_process_one, waiting.pop(0), cfg, force)] = time.time()
                done, _ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
                gate.update()
                for job in done:
                    del running[job]
                    yield job.result()
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def finish_imaging(imaging: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Head-size adjustment, and blank values that rest on a failed registration."""
    out = imaging.copy()
    if cfg.icv.method == "external_csv" and "lesion_volume_ml" in out.columns:
        ext = icv.external_scales(cfg, out["subject_id"].tolist())
        out = out.drop(columns=["head_scale"], errors="ignore").merge(
            ext[["subject_id", "head_scale"]], on="subject_id", how="left")
    lesion_cols = [c for c in out.columns if c.startswith("lesion_") and c.endswith("_ml")
                   and not c.endswith("_adj_ml") and c != "lesion_volume_unfiltered_ml"]
    if "head_scale" in out.columns:
        scale = pd.to_numeric(out["head_scale"], errors="coerce")
        if cfg.icv.method == "affine_scaling" and "reg_ok" in out.columns:
            scale = scale.where(out["reg_ok"].astype("boolean").fillna(False).astype(bool))
        for col in lesion_cols + ["black_hole_volume_ml"]:
            if col in out.columns:
                out[col.replace("_ml", "_adj_ml")] = pd.to_numeric(out[col], errors="coerce") * scale
    # a failed registration puts the tracts in the wrong place
    if "reg_ok" in out.columns:
        bad = ~out["reg_ok"].astype("boolean").fillna(True).astype(bool)
        tract_cols = [c for c in out.columns if c.startswith("lesion_") and c not in (
            "lesion_volume_ml", "lesion_count", "lesion_volume_unfiltered_ml", "lesion_source",
            "lesion_volume_adj_ml")]
        out.loc[bad, tract_cols] = np.nan
    if "fa_reg_ok" in out.columns:
        bad = ~out["fa_reg_ok"].astype("boolean").fillna(True).astype(bool)
        dti_cols = [c for c in out.columns if c.startswith(("fa_", "md_")) and c not in (
            "fa_reg_ok", "fa_reg_similarity")]
        out.loc[bad, dti_cols] = np.nan
    return out


def subject_table(imaging: pd.DataFrame, clinical: pd.DataFrame, fc_long: pd.DataFrame) -> pd.DataFrame:
    """One row per scanned subject, with whatever the two tables hold for them."""
    table = imaging.merge(clinical, on="subject_id", how="left")
    return table.merge(schemas.fc_wide(fc_long), on="subject_id", how="left")


# ---- voxelwise ---------------------------------------------------------------------------

def tbss_designs(table: pd.DataFrame, cfg: Config) -> list[dict]:
    """The voxelwise tests: who goes in, the effect, the nuisance terms, and its role."""
    on = cfg.analyses
    ok = pd.Series(True, index=table.index)
    if "fa_wholebrain" in table.columns:
        ok = pd.to_numeric(table["fa_wholebrain"], errors="coerce").notna()
    designs = []
    ms = stats.in_cohort(table, schemas.MS) & ok
    if on.rq8_cohorts and {"sex", "age", "cohort"} <= set(table.columns):
        w = stats.women(table) & ok
        pick = w & (stats.in_cohort(table, schemas.MS) | stats.in_cohort(table, schemas.IOAB))
        age = pd.to_numeric(table["age"], errors="coerce")
        pick &= age.notna()
        designs.append({"name": "rq8_ms_vs_ioab", "question": "rq8_cohorts", "role": "secondary",
                        "label": "MSBladder vs iOAB, women, at equal age", "rows": pick,
                        "effect": stats.in_cohort(table, schemas.MS).astype(float), "nuisance": age,
                        "positive": "higher in MSBladder"})
    if on.rq6_detrusor_overactivity and "do_present" in table.columns:
        do = pd.to_numeric(table["do_present"], errors="coerce")
        designs.append({"name": "rq6_do", "question": "rq6_detrusor_overactivity", "role": "exploratory",
                        "label": "DO present vs DO absent", "rows": ms & do.notna(), "effect": do,
                        "nuisance": None, "positive": "higher with DO"})
    if on.rq7_symptom_severity and "nbss_total" in table.columns:
        nbss = pd.to_numeric(table["nbss_total"], errors="coerce")
        designs.append({"name": "rq7_nbss", "question": "rq7_symptom_severity", "role": "exploratory",
                        "label": "NBSS total", "rows": ms & nbss.notna(), "effect": nbss,
                        "nuisance": None, "positive": "higher with higher NBSS"})
    return designs


def run_tbss(table: pd.DataFrame, cfg: Config, log=print) -> list[dict]:
    """Every voxelwise design, FA and MD. Writes the maps; returns one summary row per map and direction."""
    if not cfg.tbss.enabled or "fa_wholebrain" not in table.columns:
        return []
    skel = tbss.build_skeleton(cfg)
    folder = cfg.paths.shareable_dir / "tbss"
    rows = []
    for d in tbss_designs(table, cfg):
        sub = table[d["rows"]]
        effect = d["effect"][d["rows"]].to_numpy(dtype=float)
        if len(sub) < cfg.stats.min_n or np.ptp(effect) == 0 or (
                np.isin(effect, (0, 1)).all() and min((effect == 1).sum(), (effect == 0).sum()) < 3):
            rows.append({"question": d["question"], "role": d["role"], "exposure": d["label"],
                         "outcome": "skeleton FA", "test": "tbss_tfce", "n": len(sub),
                         "status": "skipped: too few subjects"})
            continue
        nuisance = None if d["nuisance"] is None else d["nuisance"][d["rows"]].to_numpy(dtype=float)
        fa_y, md_y = tbss.load_projected(cfg, sub["subject_id"].tolist())
        for metric, y, role in (("FA", fa_y, d["role"]), ("MD", md_y, "exploratory")):
            log(f"tbss      {d['name']} {metric}, {len(sub)} subjects, {cfg.tbss.permutations} permutations")
            res = tbss.permutation_tfce(y, effect, nuisance, skel, cfg.tbss.permutations, cfg.stats.seed,
                                        cfg.tbss.tfce_h, cfg.tbss.tfce_e, log=log)
            name = f"{d['name']}_{metric.lower()}"
            tbss.write_maps(res, skel, folder, name)
            summary = tbss.summarise_map(res, cfg.stats.alpha)
            record = {"design": d["name"], "metric": metric, "label": d["label"], "n": len(sub),
                      "permutations": cfg.tbss.permutations, "positive_means": d["positive"], **summary}
            tbss.write_record(folder, name, record)
            for direction, word in (("pos", d["positive"]), ("neg", d["positive"].replace("higher", "lower", 1))):
                rows.append({
                    "question": d["question"], "role": role, "exposure": d["label"],
                    "outcome": f"skeleton {metric}, {word}", "test": "tbss_tfce", "n": len(sub),
                    "estimate_name": f"skeleton voxels with p_FWE < {cfg.stats.alpha:g}",
                    "estimate": summary[f"voxels_p_below_alpha_{direction}"],
                    "p": summary[f"min_p_fwe_{direction}"],
                    "p_adjustment": "FWE across the skeleton (TFCE, permutation)",
                    "family": f"tbss | {name}", "status": "ok", "note": f"maps: tbss/{name}_*.nii.gz",
                })
    return rows


def versions() -> dict:
    out = {"mswm": __version__, "python": platform.python_version()}
    for name in ("mindglide", "antspyx", "dipy", "numpy", "scipy", "pandas", "statsmodels", "nibabel", "torch"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def run(cfg: Config, force: bool = False, view_export: bool = True, attribution: dict | None = None,
        reference_masks: dict | None = None, reference_label: str = "", log=print) -> dict:
    """Run every stage. Returns the manifest that is also written to the output folder.

    reference_masks (subject: mask file) is for the demo, which has expert lesion masks to
    show next to the pipeline's own. Study data has none, so the viewer then has no such layer.
    """
    started = time.time()
    timings = {}

    def stage(name: str) -> None:
        timings[name] = round(time.time() - stage.t0, 1)
        stage.t0 = time.time()

    stage.t0 = started

    # read and check everything that can be wrong before any slow step
    subjects = inputs.discover(cfg.paths.scans_dir, cfg.paths.local_dir / "subjects")
    if not subjects:
        raise PipelineError(f"no scans found in {cfg.paths.scans_dir}")
    clinical = schemas.load_clinical(cfg.paths.clinical_csv, cfg)
    fc_long = fc.load(cfg.paths.fc_csv, scratch=cfg.paths.local_dir)
    matched = inputs.match_ids(set(subjects), set(clinical["subject_id"]), set(fc_long["subject_id"]))
    n_anat = sum(s.has_anat for s in subjects.values())
    n_dwi = sum(s.dwi is not None for s in subjects.values())
    log(f"inputs    {len(subjects)} subjects: {n_anat} with T1 and FLAIR, {n_dwi} with diffusion. "
        f"{len(clinical)} clinical rows, {fc_long['subject_id'].nunique()} subjects with FC")
    half = [s.sid for s in subjects.values() if (s.t1 is None) != (s.flair is None)]
    if half:
        log(f"  note: a T1 or a FLAIR but not both, so no lesion numbers: {', '.join(half)}")
    for key in ("scan_without_clinical", "clinical_without_scan", "fc_without_scan"):
        if matched[key]:
            log(f"  note: {key.replace('_', ' ')}: {', '.join(matched[key])}")
    atlas.paths(cfg, log=log)
    tracts.groups(cfg)    # every tract name checked against the atlases now, not after an hour
    stage("inputs")

    rows, failed = {}, {}
    for i, (sid, row, errors, seconds) in enumerate(_process_all(subjects, cfg, force, log), 1):
        rows[sid] = row
        state = "ok" if not errors else "PARTLY FAILED: " + "; ".join(f"{k}: {v}" for k, v in errors.items())
        if errors:
            failed[sid] = errors
        log(f"subject   {i}/{len(subjects)} {sid}  {seconds:.0f} s  {state}")
    rows = [rows[sid] for sid in subjects]
    stage("subjects")

    imaging = finish_imaging(pd.DataFrame(rows), cfg)
    local = cfg.paths.local_dir
    local.mkdir(parents=True, exist_ok=True)
    imaging.to_csv(local / IMAGING_CSV, index=False)
    table = subject_table(imaging, clinical, fc_long)
    table.to_csv(local / SUBJECTS_CSV, index=False)
    log(f"wrote     {local / SUBJECTS_CSV}  (per subject, stays on this machine)")
    stage("tables")

    tests = stats.run_analyses(table, cfg)
    stage("stats")
    tbss_rows = run_tbss(table, cfg, log=log)
    if tbss_rows:
        tests = pd.concat([tests, pd.DataFrame(tbss_rows)], ignore_index=True)[stats.COLUMNS]
    stage("tbss")

    flag = lambda col: int((~table[col].astype("boolean").fillna(True).astype(bool)).sum()) if col in table else 0  # noqa: E731
    counts = {
        "subjects": len(subjects), "with_lesion_scans": n_anat, "with_dwi": n_dwi,
        "failed": len(failed), "registration_qc_failed": flag("reg_ok"), "fa_registration_qc_failed": flag("fa_reg_ok"),
        "acquisition_not_as_expected": flag("acq_as_expected"),
        "with_clinical": int(table["subject_id"].isin(clinical["subject_id"]).sum()),
        "with_fc": int(table["subject_id"].isin(fc_long["subject_id"]).sum()),
        **{c: int(stats.in_cohort(table, c).sum()) for c in schemas.COHORTS},
    }
    manifest = {
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_digest": cfg.digest(),
        "synthetic": cfg.synthetic,
        "settings": {k: v for k, v in cfg.as_dict().items() if k != "paths"},
        "versions": versions(),
        "counts": counts,
        "seconds": timings,
    }
    written = report.write(table, tests, cfg, manifest)
    manifest["seconds"]["total"] = round(time.time() - started, 1)
    (local / "run_manifest.json").write_text(
        json.dumps({**manifest, "failed_subjects": failed, "id_matching": matched}, indent=2, default=str),
        encoding="utf-8")
    for path in written:
        log(f"wrote     {path}")
    if view_export:
        viewer_export.export(cfg, list(subjects), viewer_export.default_out(cfg), attribution=attribution,
                             reference_masks=reference_masks, reference_label=reference_label, log=log)
    return manifest

"""The synthetic demo, start to finish, all of it under one folder (demo/ by default).

1. Fetch the public scans: 30 Open MS patients and 38 OpenNeuro diffusion scans.
2. Process them as they come: lesions and registrations for Open MS, a quick tensor
   fit and registration for the diffusion scans. This is also the lesion validation.
3. Build the synthetic subjects and their made-up tables (see synthetic.py).
4. Run the full pipeline on them, exactly as on patient data.
5. Report whether the planted effects were found, and how healthy-scan FA compares
   with what is expected.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd

from mswm import pipeline, public, space, synthetic, validation
from mswm.config import Config


def _reuse_anatomy(src_cfg: Config, syn_cfg: Config, plan: pd.DataFrame) -> None:
    """The MS subjects' anatomy was already processed as Open MS patients. Copy it over once."""
    for r in plan[plan["openms"].notna()].itertuples():
        src, dst = space.anat_dir(src_cfg, r.openms), space.anat_dir(syn_cfg, r.subject_id)
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)


def run_demo(base: Config, root: Path, force: bool = False, log=print) -> dict:
    started = time.time()
    layout = synthetic.Layout(Path(root).resolve())
    log(f"demo      everything goes under {layout.root}")
    public.fetch_openms(layout.openms, log=log)
    public.fetch_dwi(layout.dwi, log=log)

    src_cfg = synthetic.source_config(base, layout)
    src_cfg.preprocessing.motion_correction = False   # the sources only need an FA map to register
    sources = synthetic.subjects_for_sources(layout, public.OPENMS_IDS, public.dwi_ids())
    log(f"sources   processing {len(sources)} public scans as they come")
    failed = {}
    for i, (sid, _row, errors, seconds) in enumerate(pipeline._process_all(sources, src_cfg, force, log), 1):
        if errors:
            failed[sid] = errors
        log(f"source    {i}/{len(sources)} {sid}  {seconds:.0f} s  {'ok' if not errors else errors}")
    validation.validate_lesions(src_cfg, layout.openms, [s for s in public.OPENMS_IDS if s not in failed],
                                layout.validation, log=log)

    plan = synthetic.assignments([s for s in public.OPENMS_IDS if s not in failed],
                                 [s for s in public.dwi_ids() if s not in failed])
    synthetic.build_scans(src_cfg, layout, plan, log=log)
    plan.to_csv(layout.root / "synthetic" / "assignments.csv", index=False)
    truth = synthetic.true_burden(src_cfg, layout, plan)
    clinical, fc_table = synthetic.make_tables(plan, truth)
    clinical.to_csv(layout.clinical, index=False)
    fc_table.to_csv(layout.fc, index=False)
    log(f"tables    {len(clinical)} clinical rows, {len(fc_table)} FC values, all SYNTHETIC")

    syn_cfg = synthetic.synthetic_config(base, layout)
    _reuse_anatomy(src_cfg, syn_cfg, plan)
    experts = {r.subject_id: layout.scans / r.subject_id / "anat" / "consensus_lesion.nii.gz"
               for r in plan[plan["openms"].notna()].itertuples()}
    manifest = pipeline.run(syn_cfg, force=force, attribution=synthetic.attribution(plan),
                            reference_masks=experts, reference_label="Expert mask (Open MS)", log=log)

    tests = pd.read_csv(syn_cfg.paths.shareable_dir / "group_summary.csv")
    table = pd.read_csv(syn_cfg.paths.local_dir / "subjects.csv", low_memory=False)
    found = synthetic.recovery(tests, base.stats.alpha)
    validation.recovery_report(found, layout.validation)
    validation.validate_dti(table, syn_cfg, layout.validation, log=log)
    n_found = int((found["found"] == "yes").sum())
    log(f"planted   {n_found} of {len(found)} planted effects found")
    summary = {"seconds": round(time.time() - started), "planted_found": n_found, "planted": len(found),
               "failed_sources": failed, "run": manifest["counts"]}
    (layout.validation / "demo_run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary

"""Write what the viewer shows: small 8-bit volumes and the numbers for each subject.

Each subject is shown on one 1 mm grid. With a FLAIR, that grid is the FLAIR's,
resampled to 1 mm and cropped to the head; the T1 is already on it, and FA and MD
are brought onto it through the template, for display only (every number in the
tables was measured on the scan's own grid). A subject with diffusion alone is shown
on its FA grid. The template view holds the skeleton and the voxelwise results.

Everything written here is derived from a subject's scans. By default it goes under
outputs/local and is served to the browser from there. Only public or synthetic
subjects are ever exported into a folder the public site is built from.
"""
from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from mswm import atlas, dwi, lesions, space, tracts
from mswm.config import Config
from mswm.errors import PipelineError

VOXEL_MM = 1.0
MARGIN_VOXELS = 4
MD_WHITE = 3.0          # the MD, in 10^-3 mm2/s, drawn as white. free water is about 3
P_WHITE = 4.0           # -log10(p) drawn as white in the voxelwise maps: p = 0.0001
INDEX_FILE = "index.json"
SUMMARY_FILE = "summary.json"
TEMPLATE_ID = "_template"
# bits of the masks layer
LESION_BIT, BLACK_HOLE_BIT, REFERENCE_BIT = 1, 2, 4

ATTRIBUTION_FILE = "attribution.txt"


def default_out(cfg: Config) -> Path:
    """Beside the other per-subject outputs, which never leave the machine."""
    return cfg.paths.local_dir / "viewer"


def to_uint8(values: np.ndarray, white: float) -> np.ndarray:
    """0 to `white` onto 0..255, clipped. The viewer turns a byte back with byte / 255 * white."""
    return np.round(np.clip(np.nan_to_num(values) / white, 0, 1) * 255).astype(np.uint8)


def robust_uint8(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """An MRI intensity onto 0..255, with the 99.5th percentile inside the head as white."""
    ref = values[mask] if mask is not None and mask.any() else values[values > 0]
    white = float(np.percentile(ref, 99.5)) if ref.size else 1.0
    return to_uint8(values, white if white > 0 else 1.0)


def _write(path: Path, volume: np.ndarray) -> None:
    # x fastest, then y, then z: the order a 3D texture is uploaded in
    with gzip.open(path, "wb", compresslevel=6) as out:
        out.write(np.ascontiguousarray(volume.transpose(2, 1, 0)).tobytes())


def _box(mask: np.ndarray) -> tuple[slice, slice, slice]:
    if not mask.any():
        return tuple(slice(0, s) for s in mask.shape)
    box = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        hit = np.flatnonzero(mask.any(axis=other))
        box.append(slice(max(hit[0] - MARGIN_VOXELS, 0), min(hit[-1] + 1 + MARGIN_VOXELS, mask.shape[axis])))
    return tuple(box)


def reference_grid(source: Path, out: Path) -> Path:
    """A 1 mm grid with RAS axes covering the source image, written as an empty NIfTI."""
    import nibabel as nib
    from nibabel.processing import resample_to_output

    img = nib.load(str(source))
    data = np.asarray(img.dataobj, dtype=np.float32).reshape(img.shape[:3])
    grid = resample_to_output(nib.Nifti1Image(data, img.affine), voxel_sizes=VOXEL_MM, order=1)
    nib.save(grid, str(out))
    return out


def _on_grid(src: Path, grid: Path, order: int) -> np.ndarray:
    """An image already in the grid's space, resampled onto it."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    img = nib.load(str(src))
    data = np.asarray(img.dataobj, dtype=np.float32).reshape(img.shape[:3])
    out = resample_from_to(nib.Nifti1Image(data, img.affine), nib.load(str(grid)), order=order)
    return np.asarray(out.dataobj)


def _through(chain: space.Chain, src: Path, grid: Path, tmp: Path, interp: str) -> np.ndarray:
    import nibabel as nib

    space.apply(chain, grid, src, tmp, interp)
    data = np.asarray(nib.load(str(tmp)).dataobj)
    tmp.unlink(missing_ok=True)
    return data


def coded_tracts(labelmaps: dict[str, np.ndarray], groups: dict, tested: list[str]) -> np.ndarray:
    """One code per tested tract (1, 2, ...), left and right alike, in config order.

    Where two tracts overlap the one listed first wins, so the ATR shows through the
    internal capsule.
    """
    shape = next(iter(labelmaps.values())).shape
    coded = np.zeros(shape, np.uint8)
    for code, name in reversed(list(enumerate(tested, start=1))):
        coded[tracts.in_tract(labelmaps, groups[name])] = code
    return coded


def tract_places(coded: np.ndarray, tested: list[str]) -> list[dict]:
    """Where to jump to for each tract: the tract's own voxel nearest its centre."""
    out = []
    for code, name in enumerate(tested, start=1):
        inside = np.argwhere(coded == code)
        if len(inside):
            nearest = inside[np.argmin(((inside - inside.mean(axis=0)) ** 2).sum(axis=1))]
            out.append({"tract": name, "voxel": [int(v) for v in nearest]})
    return out


def lesion_list(mask: np.ndarray, limit: int = 60) -> list[dict]:
    """Separate lesions on the viewer grid, largest first: where each one is and how big."""
    from scipy import ndimage

    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return []
    sizes = np.bincount(labels.ravel())[1:]
    centres = ndimage.center_of_mass(mask, labels, range(1, n + 1))
    order = np.argsort(-sizes)[:limit]
    out = []
    for i in order:
        voxel = [int(round(c)) for c in centres[i]]
        if labels[tuple(voxel)] != i + 1:   # a curved lesion's centre can fall outside it
            hits = np.argwhere(labels == i + 1)
            voxel = [int(v) for v in hits[np.argmin(((hits - centres[i]) ** 2).sum(axis=1))]]
        out.append({"voxel": voxel, "ml": round(float(sizes[i]) * VOXEL_MM ** 3 / 1000, 4)})
    return out


def _numbers(row: dict, cfg: Config) -> dict:
    def number(key: str):
        value = row.get(key)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return round(value, 4) if np.isfinite(value) else None

    keys = ["lesion_volume_ml", "lesion_volume_adj_ml", "lesion_count", "black_hole_volume_ml",
            "black_hole_volume_adj_ml", "head_scale", "reg_similarity", "flair_t1_overlap",
            "fa_wholebrain", "md_wholebrain", "fa_reg_similarity", "motion_mean_mm", "motion_max_mm",
            "n_directions", "b_value", "n_b0", "age", "nbss_total", "do_present"]
    out = {k: number(k) for k in keys}
    out["tracts"] = {t: {"lesion_ml": number(f"lesion_{t}_adj_ml"), "lesion_pct": number(f"lesion_{t}_pct"),
                         "fa": number(f"fa_{t}"), "md": number(f"md_{t}"), "fa_nawm": number(f"fa_{t}_nawm")}
                     for t in cfg.tracts.tested}
    for flag in ("reg_ok", "fa_reg_ok", "acq_as_expected"):
        value = row.get(flag)
        out[flag] = None if value is None or (isinstance(value, float) and np.isnan(value)) else bool(value)
    cohort = row.get("cohort")
    out["cohort"] = cohort if isinstance(cohort, str) else None
    return out


def export_subject(sid: str, cfg: Config, out_dir: Path, row: dict | None = None,
                   reference_mask: Path | None = None, attribution: str = "", reference_label: str = "") -> Path:
    """Write one subject's viewer files. Returns the subject's folder."""

    a_dir, d_dir = space.anat_dir(cfg, sid), space.dwi_dir(cfg, sid)
    has_anat = (a_dir / lesions.LESION_FILE).is_file() and (a_dir / lesions.T1_ON_FLAIR).is_file()
    has_dwi = (d_dir / dwi.FA_FILE).is_file()
    if not (has_anat or has_dwi):
        raise PipelineError(f"{sid}: not processed yet, run the pipeline first")
    folder = Path(out_dir) / sid
    folder.mkdir(parents=True, exist_ok=True)
    work = space.subject_dir(cfg, sid) / "viewer_grid.nii.gz"
    groups = tracts.groups(cfg)
    tested = list(cfg.tracts.tested)
    layers: dict[str, np.ndarray] = {}

    if has_anat:
        flair = a_dir / "flair_source.txt"
        flair_path = Path(flair.read_text(encoding="utf-8").strip()) if flair.is_file() else None
        if flair_path is None or not flair_path.is_file():
            raise PipelineError(f"{sid}: the FLAIR this subject was processed from is missing")
        reference_grid(flair_path, work)
        brain = _on_grid(a_dir / lesions.SEG_FILE, work, 0) > 0
        box = _box(brain)
        layers["flair"] = robust_uint8(_on_grid(flair_path, work, 1), brain)
        layers["t1"] = robust_uint8(_on_grid(a_dir / lesions.T1_ON_FLAIR, work, 1), brain)
        lesion = _on_grid(a_dir / lesions.LESION_FILE, work, 0) > 0.5
        masks = lesion.astype(np.uint8) * LESION_BIT
        masks |= (_on_grid(a_dir / lesions.BLACK_HOLE_FILE, work, 0) > 0.5).astype(np.uint8) * BLACK_HOLE_BIT
        if reference_mask is not None and reference_mask.is_file():
            masks |= (_on_grid(reference_mask, work, 0) > 0.5).astype(np.uint8) * REFERENCE_BIT
        layers["masks"] = masks
        maps = {k: _on_grid(a_dir / tracts.atlas_file(k), work, 0).astype(np.int16) for k in tracts.ATLAS_KEYS}
        layers["tracts"] = coded_tracts(maps, groups, tested)
        if has_dwi and space.chain_ready(space.fa_to_mni(cfg, sid)):
            chain = space.mni_to_flair(cfg, sid) + space.fa_to_mni(cfg, sid)
            layers["fa"] = to_uint8(_through(chain, d_dir / dwi.FA_FILE, work, folder / "tmp.nii.gz", "linear"), 1.0)
            layers["md"] = to_uint8(_through(chain, d_dir / dwi.MD_FILE, work, folder / "tmp.nii.gz", "linear"),
                                    MD_WHITE)
        grid_space = "anatomy"
    else:
        reference_grid(d_dir / dwi.FA_FILE, work)
        brain = _on_grid(d_dir / dwi.MASK_FILE, work, 0) > 0.5
        box = _box(brain)
        layers["fa"] = to_uint8(_on_grid(d_dir / dwi.FA_FILE, work, 1), 1.0)
        layers["md"] = to_uint8(_on_grid(d_dir / dwi.MD_FILE, work, 1), MD_WHITE)
        maps = {k: _on_grid(d_dir / tracts.atlas_file(k), work, 0).astype(np.int16) for k in tracts.ATLAS_KEYS}
        layers["tracts"] = coded_tracts(maps, groups, tested)
        grid_space = "diffusion"
    work.unlink(missing_ok=True)

    layers = {k: np.ascontiguousarray(v[box]) for k, v in layers.items()}
    dims = [int(s) for s in next(iter(layers.values())).shape]
    files = {}
    for name, data in layers.items():
        files[name] = f"{name}.u8.gz"
        _write(folder / files[name], data)
    meta = {
        "id": sid, "kind": "subject", "space": grid_space, "dims": dims, "voxel_mm": VOXEL_MM,
        "orientation": "RAS", "layers": files, "white": {"fa": 1.0, "md": MD_WHITE},
        "mask_bits": {"lesion": LESION_BIT, "black_hole": BLACK_HOLE_BIT, "reference": REFERENCE_BIT},
        "has_reference": bool("masks" in layers and (layers["masks"] & REFERENCE_BIT).any()),
        "reference_label": reference_label,
        "tracts": {str(i): name for i, name in enumerate(tested, start=1)},
        "places": tract_places(layers["tracts"], tested),
        "lesions": lesion_list((layers["masks"] & LESION_BIT) > 0) if "masks" in layers else [],
        "stats": _numbers(row or {}, cfg),
        "synthetic": bool(cfg.synthetic),
        "attribution": attribution,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return folder


def export_template(cfg: Config, out_dir: Path, log=print) -> Path | None:
    """The template view: FMRIB58 FA and the MNI T1, the tracts, the skeleton and every TBSS map."""
    import nibabel as nib

    ref = atlas.paths(cfg)
    folder = Path(out_dir) / TEMPLATE_ID
    folder.mkdir(parents=True, exist_ok=True)

    def load(path):
        return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)

    brain = load(ref["mni_mask"]) > 0
    box = _box(brain)
    fa = load(ref["fa_template"]) / atlas.FA_TEMPLATE_SCALE
    skeleton = (load(ref["skeleton"]) / atlas.FA_TEMPLATE_SCALE) >= cfg.tbss.skeleton_threshold
    maps = {k: load(ref[k]).astype(np.int16) for k in tracts.ATLAS_KEYS}
    tested = list(cfg.tracts.tested)
    layers = {"t1": robust_uint8(load(ref["mni_t1"]), brain), "fa": to_uint8(fa, 1.0),
              "tracts": coded_tracts(maps, tracts.groups(cfg), tested),
              "skeleton": skeleton.astype(np.uint8)}
    results = []
    tbss_dir = cfg.paths.shareable_dir / "tbss"
    for record in sorted(tbss_dir.glob("*.json")) if tbss_dir.is_dir() else []:
        info = json.loads(record.read_text(encoding="utf-8"))
        name = record.stem
        for direction in ("pos", "neg"):
            path = tbss_dir / f"{name}_one_minus_p_{direction}.nii.gz"
            if path.is_file():
                p = 1.0 - load(path)
                logp = np.where(skeleton & (p < 1), -np.log10(np.clip(p, 1e-6, 1)), 0)
                layers[f"{name}_{direction}"] = to_uint8(logp, P_WHITE)
        results.append({"name": name, **info})
    layers = {k: np.ascontiguousarray(v[box]) for k, v in layers.items()}
    files = {}
    for name, data in layers.items():
        files[name] = f"{name}.u8.gz"
        _write(folder / files[name], data)
    meta = {"id": TEMPLATE_ID, "kind": "template", "space": "template",
            "dims": [int(s) for s in layers["fa"].shape], "voxel_mm": 1.0, "orientation": "RAS",
            "layers": files, "white": {"fa": 1.0, "p": P_WHITE},
            "tracts": {str(i): name for i, name in enumerate(tested, start=1)},
            "places": tract_places(layers["tracts"], tested), "tbss": results,
            "alpha": cfg.stats.alpha, "synthetic": bool(cfg.synthetic),
            "attribution": "FMRIB58 FA template, MNI152 T1 and JHU atlases from FSL (non-commercial licence)."}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"viewer    template, {len(results)} voxelwise maps")
    return folder


def write_index(out_dir: Path) -> list[str]:
    """List every exported subject with its numbers, for the menu and the per-subject table."""
    out_dir = Path(out_dir)
    rows = []
    for path in sorted(out_dir.glob("*/meta.json"), key=lambda p: p.parent.name):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("kind") != "subject":
            continue
        rows.append({"id": meta["id"], "space": meta["space"], **meta["stats"]})
    has_template = (out_dir / TEMPLATE_ID / "meta.json").is_file()
    index = {"subjects": [r["id"] for r in rows], "measurements": rows, "template": has_template}
    (out_dir / INDEX_FILE).write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index["subjects"]


FC_SHOWN = 5        # connections listed per FC family beyond those that pass FDR
FC_Q_SHOWN = 0.25   # and any connection with q below this


def trim_fc(tests: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep every non-FC test, and of the thousands of FC tests only those worth listing.

    For each FC family (one exposure, bladder state and FC analysis) the viewer gets
    a one-line count and the connections with the smallest p. The full table stays in
    group_summary.csv.
    """
    other, by_family = [], {}
    for t in tests:
        if t.get("state") and t.get("analysis") and t.get("family"):
            by_family.setdefault(t["family"], []).append(t)
        else:
            other.append(t)
    kept, families = [], []
    for family, rows in by_family.items():
        ran = sorted((r for r in rows if r.get("p") is not None), key=lambda r: r["p"])
        qs = [r["q"] for r in ran if r.get("q") is not None]
        first = rows[0]
        families.append({"family": family, "question": first["question"], "exposure": first["exposure"],
                         "role": first["role"], "state": first["state"], "analysis": first["analysis"],
                         "n": max((r.get("n") or 0 for r in rows), default=0), "tested": len(ran),
                         "passed": sum(q < FC_Q_ALPHA for q in qs), "min_q": min(qs) if qs else None})
        kept += [r for i, r in enumerate(ran) if i < FC_SHOWN or (r.get("q") is not None and r["q"] < FC_Q_SHOWN)]
    return other + kept, families


FC_Q_ALPHA = 0.05


def write_summary(cfg: Config, out_dir: Path) -> bool:
    """Put the group summary where the viewer can read it. False when there is none yet."""
    source = cfg.paths.shareable_dir / "group_summary.json"
    target = Path(out_dir) / SUMMARY_FILE
    if not source.is_file():
        target.unlink(missing_ok=True)
        return False
    summary = json.loads(source.read_text(encoding="utf-8"))
    summary["tests"], summary["fc_families"] = trim_fc(summary["tests"])
    summary["alpha"] = cfg.stats.alpha
    text = cfg.paths.shareable_dir / "group_summary.md"
    summary["markdown"] = text.read_text(encoding="utf-8") if text.is_file() else ""
    target.write_text(json.dumps(summary), encoding="utf-8")
    return True


def _processed(cfg: Config, sid: str) -> bool:
    return ((space.anat_dir(cfg, sid) / lesions.LESION_FILE).is_file()
            or (space.dwi_dir(cfg, sid) / dwi.FA_FILE).is_file())


def export(cfg: Config, subjects: list[str], out_dir: Path, only=None, attribution: dict | None = None,
           reference_masks: dict | None = None, reference_label: str = "", force: bool = False,
           log=print) -> list[str]:
    """Export the named subjects (default: every processed one), the template and the summary.

    A folder left over from a subject that is no longer exported is removed, so the
    viewer never lists a scan from an earlier, different run. Returns the IDs listed.
    """
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    table_path = cfg.paths.local_dir / "subjects.csv"
    if table_path.is_file():
        table = pd.read_csv(table_path, dtype={"subject_id": str}, low_memory=False)
        rows = {r["subject_id"]: r for r in table.to_dict("records")}
    wanted = list(only) if only else [s for s in subjects if _processed(cfg, s)]
    unknown = [s for s in wanted if s not in subjects]
    if unknown:
        raise PipelineError(f"no subject called: {', '.join(unknown)}")
    for meta in out_dir.glob("*/meta.json"):
        if meta.parent.name not in wanted and meta.parent.name != TEMPLATE_ID:
            shutil.rmtree(meta.parent)
    for sid in wanted:
        target = out_dir / sid / "meta.json"
        newest = max((p.stat().st_mtime for p in space.subject_dir(cfg, sid).rglob("*.json")), default=0)
        if table_path.is_file():
            newest = max(newest, table_path.stat().st_mtime)
        if not force and target.is_file() and target.stat().st_mtime >= newest:
            continue
        export_subject(sid, cfg, out_dir, rows.get(sid), (reference_masks or {}).get(sid),
                       (attribution or {}).get(sid, ""), reference_label)
        log(f"viewer    {sid}")
    export_template(cfg, out_dir, log=log)
    write_summary(cfg, out_dir)
    return write_index(out_dir)

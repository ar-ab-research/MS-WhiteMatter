"""Lesion load and white matter integrity inside each tract.

The two atlases are brought onto the subject's own grids, so lesion volumes are
measured on the FLAIR's voxels and FA and MD on the diffusion scan's, and neither
the lesion mask nor the FA and MD maps are ever resampled for these numbers.

Every tract pools its left and right labels into one set of voxels. The two atlases
overlap in places (the ATR runs through the anterior limb of the internal capsule),
so a voxel can count towards two tracts. Each tract is its own exposure, so that is
not double counting within any one test.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mswm import atlas, dwi, lesions, space
from mswm.config import Config
from mswm.errors import PipelineError

ATLAS_KEYS = ("tracts", "labels")
LESION_ON_DWI = "lesion_on_dwi.nii.gz"
TRACTS_JSON = "tracts.json"


def atlas_file(kind: str) -> str:
    return f"atlas_{kind}.nii.gz"


def groups(cfg: Config) -> dict[str, dict[str, list[int]]]:
    """Label values per atlas for every tested tract and every part."""
    names = atlas.all_label_names(atlas.paths(cfg))
    return atlas.label_values({**cfg.tracts.tested, **cfg.tracts.parts}, names)


def in_tract(labelmaps: dict[str, np.ndarray], wanted: dict[str, list[int]]) -> np.ndarray:
    """True for the voxels in any of the listed labels of either atlas."""
    shape = next(iter(labelmaps.values())).shape
    out = np.zeros(shape, dtype=bool)
    for key, values in wanted.items():
        out |= np.isin(labelmaps[key], values)
    return out


def lesion_loads(labelmaps: dict[str, np.ndarray], lesion: np.ndarray, groups_: dict,
                 voxel_mm3: float, head_scale: float | None) -> dict:
    """Lesion mL inside each tract, raw and adjusted for head size, the tract's size and the share lesioned."""
    out = {}
    for name, wanted in groups_.items():
        tract = in_tract(labelmaps, wanted)
        size_ml = float(tract.sum() * voxel_mm3 / 1000)
        ml = float((tract & lesion).sum() * voxel_mm3 / 1000)
        out[f"lesion_{name}_ml"] = ml
        out[f"lesion_{name}_adj_ml"] = ml * head_scale if head_scale else np.nan
        out[f"lesion_{name}_pct"] = 100 * ml / size_ml if size_ml else np.nan
    return out


def integrity(labelmaps: dict[str, np.ndarray], fa: np.ndarray, md: np.ndarray, mask: np.ndarray,
              groups_: dict, min_fa: float, min_voxels: int, lesion: np.ndarray | None = None) -> dict:
    """Mean FA and MD in each tract, three ways.

    fa_<tract>         voxels with FA of at least min_fa, the tested measure
    fa_<tract>_allvox  every voxel of the tract inside the brain, as a sensitivity check:
                       in MS, damaged white matter can fall below min_fa and the main
                       measure then leaves it out
    fa_<tract>_nawm    as the tested measure, with lesion voxels taken out, for normal-
                       appearing white matter. only when the subject has a lesion mask
    A tract left with fewer than min_voxels voxels gets no value.
    """
    out = {}
    mask = mask.astype(bool)
    for name, wanted in groups_.items():
        tract = in_tract(labelmaps, wanted) & mask
        variants = {"": tract & (fa >= min_fa), "_allvox": tract}
        if lesion is not None:
            variants["_nawm"] = tract & (fa >= min_fa) & ~lesion
        for suffix, keep in variants.items():
            enough = keep.sum() >= min_voxels
            out[f"fa_{name}{suffix}"] = float(fa[keep].mean()) if enough else np.nan
            out[f"md_{name}{suffix}"] = float(md[keep].mean()) if enough else np.nan
        out[f"tract_{name}_voxels"] = int(variants[""].sum())
    return out


def _labelmaps_on(chain: space.Chain, fixed: Path, folder: Path, cfg: Config) -> dict[str, np.ndarray]:
    """Both atlases on a subject grid, warped again only when the registration changed."""
    import nibabel as nib

    ref = atlas.paths(cfg)
    out = {}
    for key in ATLAS_KEYS:
        target = folder / atlas_file(key)
        if not target.is_file() or target.stat().st_mtime < space.chain_mtime(chain):
            space.apply(chain, fixed, ref[key], target, "genericLabel")
        img = nib.load(str(target))
        out[key] = np.asarray(img.dataobj).astype(np.int16).reshape(img.shape[:3])
    return out


def lesion_subject(sid: str, flair: Path, cfg: Config, head_scale: float | None) -> dict:
    """Lesion load per tract, on the FLAIR grid."""
    import nibabel as nib

    folder = space.anat_dir(cfg, sid)
    maps = _labelmaps_on(space.mni_to_flair(cfg, sid), flair, folder, cfg)
    lesion_img = nib.load(str(folder / lesions.LESION_FILE))
    lesion = np.asarray(lesion_img.dataobj) > 0
    if next(iter(maps.values())).shape != lesion.shape:
        raise PipelineError(f"{sid}: the warped atlas and the lesion mask are not on the same grid")
    voxel = float(abs(np.linalg.det(lesion_img.affine[:3, :3])))
    return lesion_loads(maps, lesion, groups(cfg), voxel, head_scale)


def integrity_subject(sid: str, cfg: Config, with_lesions: bool) -> dict:
    """Mean FA and MD per tract, on the diffusion grid.

    With with_lesions, the FLAIR lesion mask is carried to the diffusion grid through
    the template (one composed resampling) and grown by one voxel, since an FA map
    is blurrier than a FLAIR and the rim of a lesion is not normal tissue.
    """
    import nibabel as nib
    from scipy import ndimage

    folder = space.dwi_dir(cfg, sid)
    fa_path = folder / dwi.FA_FILE
    maps = _labelmaps_on(space.mni_to_fa(cfg, sid), fa_path, folder, cfg)
    fa = np.asarray(nib.load(str(fa_path)).dataobj, dtype=np.float32)
    md = np.asarray(nib.load(str(folder / dwi.MD_FILE)).dataobj, dtype=np.float32)
    mask = np.asarray(nib.load(str(folder / dwi.MASK_FILE)).dataobj) > 0
    lesion = None
    if with_lesions:
        chain = space.flair_to_fa(cfg, sid)
        target = folder / LESION_ON_DWI
        source = space.anat_dir(cfg, sid) / lesions.LESION_FILE
        if (not target.is_file() or target.stat().st_mtime < space.chain_mtime(chain)
                or target.stat().st_mtime < source.stat().st_mtime):
            space.apply(chain, fa_path, source, target, "genericLabel")
        lesion = np.asarray(nib.load(str(target)).dataobj) > 0
        lesion = ndimage.binary_dilation(lesion, structure=np.ones((3, 3, 3), bool)) if lesion.any() else lesion
    out = integrity(maps, fa, md, mask, groups(cfg), cfg.tracts.min_fa, cfg.tracts.min_voxels, lesion)
    (folder / TRACTS_JSON).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out

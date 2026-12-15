"""The anatomical scans: FLAIR to T1, T1 to the template, and head size from the latter.

The T1 is corrected for intensity bias (N4) once and that copy is what gets
registered and what the black holes are read from. Lesions are kept out of the
deformable part of the T1-to-template registration so they do not pull on the warp.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mswm import atlas, icv, lesions, space
from mswm.config import Config
from mswm.errors import PipelineError

T1_N4 = "t1_n4.nii.gz"
LESION_ON_T1 = "lesion_on_t1.nii.gz"
REGISTER_JSON = "register.json"

TRANSFORMS = {"fast": "antsRegistrationSyNQuick[s]", "accurate": "antsRegistrationSyN[s]"}
# correlation between the warped T1 and the template inside the brain. good
# registrations of a T1 to a T1 template sit well above this
MIN_SIMILARITY = 0.5
# a FLAIR and a T1 of the same head, rigidly aligned, correlate well inside the brain
# whatever the contrast does there; a failed alignment does not
MIN_FLAIR_OVERLAP = 0.7


class RegistrationError(PipelineError):
    """ANTs failed, or produced a transform that cannot be right."""


def similarity(warped: np.ndarray, template: np.ndarray, mask: np.ndarray) -> float:
    a, b = warped[mask], template[mask]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _settings(cfg: Config) -> dict:
    r = cfg.registration
    return {"speed": r.speed, "mask_lesions": r.mask_lesions, "seed": r.seed,
            "lesion_method": cfg.lesions.method, "min_lesion_mm3": cfg.lesions.min_lesion_mm3}


def bias_corrected(sid: str, t1: Path, cfg: Config) -> Path:
    import ants

    out = space.anat_dir(cfg, sid) / T1_N4
    if out.is_file() and out.stat().st_mtime >= Path(t1).stat().st_mtime:
        return out
    img = ants.image_read(str(t1))
    if img.dimension == 4:
        raise PipelineError(f"{sid}: the T1 is 4D, expected one volume")
    out.parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(ants.n4_bias_field_correction(img), str(out))
    return out


def _at_most_1mm(img):
    """The image itself if no voxel side is finer than 1 mm, else a copy resampled to 1 mm."""
    import ants

    if min(img.spacing) >= 1.0:
        return img
    return ants.resample_image(img, tuple(max(s, 1.0) for s in img.spacing), use_voxels=False, interp_type=0)


def _brain_overlap(flair_on_t1, t1) -> float:
    """How well the FLAIR sits on the T1: the share of each one's head inside the other's."""
    a = flair_on_t1.numpy() > np.percentile(flair_on_t1.numpy(), 70)
    b = t1.numpy() > np.percentile(t1.numpy(), 70)
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def _cached(folder: Path, sources: list[Path], cfg: Config) -> dict | None:
    record = folder / REGISTER_JSON
    if not record.is_file():
        return None
    if any(record.stat().st_mtime < p.stat().st_mtime for p in sources):
        return None
    saved = json.loads(record.read_text(encoding="utf-8"))
    return saved if saved.get("settings") == _settings(cfg) else None


def register(sid: str, t1: Path, flair: Path, cfg: Config, force: bool = False) -> dict:
    """FLAIR to T1 (rigid) and T1 to template (affine + SyN). Returns QC numbers and head size.

    The lesion segmentation has to exist first: its mask is carried to the T1 and
    kept out of the deformable stage.
    """
    folder = space.anat_dir(cfg, sid)
    t1_n4 = bias_corrected(sid, t1, cfg)
    lesion_path = folder / lesions.LESION_FILE
    chains = space.flair_to_t1(cfg, sid) + space.t1_to_mni(cfg, sid) + space.mni_to_t1(cfg, sid)
    if not force and space.chain_ready(chains):
        saved = _cached(folder, [t1_n4, Path(flair), lesion_path], cfg)
        if saved is not None:
            saved["registered_now"] = False
            return saved

    import ants

    space.deterministic(cfg)
    ref = atlas.paths(cfg)
    (folder / "reg").mkdir(parents=True, exist_ok=True)
    t1_img = ants.image_read(str(t1_n4))
    flair_img = ants.image_read(str(flair))
    # a rigid transform lives in scanner space, so it can be found on 1 mm copies and
    # applied to the full-resolution images. on a 0.2 mm FLAIR that is many times faster
    t1_1mm, flair_1mm = (_at_most_1mm(img) for img in (t1_img, flair_img))
    try:
        rigid = ants.registration(fixed=t1_1mm, moving=flair_1mm, type_of_transform="Rigid",
                                  outprefix=str(space.prefix(cfg, sid, "flair_to_t1")))
    except Exception as exc:  # noqa: BLE001  ants raises plain exceptions of several types
        raise RegistrationError(f"{sid}: FLAIR to T1 registration failed ({exc})") from exc
    overlap = _brain_overlap(rigid["warpedmovout"], t1_1mm)

    lesion_on_t1 = folder / LESION_ON_T1
    space.apply(space.flair_to_t1(cfg, sid), t1_n4, lesion_path, lesion_on_t1, "genericLabel")
    kwargs = {}
    if cfg.registration.mask_lesions:
        lesion = ants.image_read(str(lesion_on_t1))
        if lesion.sum() > 0:
            # 1 everywhere except inside lesions. ants uses it in the deformable stage only
            kwargs["moving_mask"] = ants.threshold_image(lesion, 0.5, 1e9, 0, 1)
    fixed = ants.image_read(str(ref["mni_t1"]))
    try:
        reg = ants.registration(fixed=fixed, moving=t1_img, outprefix=str(space.prefix(cfg, sid, "t1_to_mni")),
                                type_of_transform=TRANSFORMS[cfg.registration.speed], **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise RegistrationError(f"{sid}: T1 to template registration failed ({exc})") from exc
    if not space.chain_ready(chains):
        raise RegistrationError(f"{sid}: registration did not write its transforms")

    mask = ants.image_read(str(ref["mni_mask"])).numpy() > 0
    scale = icv.head_scale(Path(f"{space.prefix(cfg, sid, 't1_to_mni')}{space.AFFINE}"))
    result = {
        "head_scale": scale,
        "reg_similarity": similarity(reg["warpedmovout"].numpy(), fixed.numpy(), mask),
        "flair_t1_overlap": overlap,
        "settings": _settings(cfg),
    }
    result["reg_ok"] = bool(icv.plausible(scale) and result["reg_similarity"] >= MIN_SIMILARITY
                            and overlap >= MIN_FLAIR_OVERLAP)
    (folder / REGISTER_JSON).write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["registered_now"] = True
    return result

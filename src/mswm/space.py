"""Where each subject's files live, and the chains of transforms between the four spaces.

The spaces are the FLAIR, the T1, the diffusion scan and the template (FSL's 1 mm
MNI152). Three registrations link them, each run once per subject:

    FLAIR -> T1          rigid             anat/reg/flair_to_t1_
    T1    -> template    affine + SyN      anat/reg/t1_to_mni_
    FA    -> template    affine + SyN      dwi/reg/fa_to_mni_

A chain is a list of (transform file, invert) in the order ANTs takes it: to bring
an image from space A to space C through B, the B-to-C transforms come first and the
A-to-B ones after. ANTs composes the chain into one resampling, so an image is never
interpolated twice on its way.
"""
from __future__ import annotations

import os
from pathlib import Path

from mswm.config import Config

AFFINE = "0GenericAffine.mat"
WARP = "1Warp.nii.gz"
INVERSE_WARP = "1InverseWarp.nii.gz"

Chain = list[tuple[Path, bool]]


def subject_dir(cfg: Config, sid: str) -> Path:
    """Where one subject's derived files live. Under outputs/local, so never shared."""
    return cfg.paths.local_dir / "subjects" / sid


def anat_dir(cfg: Config, sid: str) -> Path:
    return subject_dir(cfg, sid) / "anat"


def dwi_dir(cfg: Config, sid: str) -> Path:
    return subject_dir(cfg, sid) / "dwi"


def prefix(cfg: Config, sid: str, name: str) -> Path:
    """Path prefix ANTs writes one registration's transforms under."""
    folder = dwi_dir(cfg, sid) if name == "fa_to_mni" else anat_dir(cfg, sid)
    return folder / "reg" / f"{name}_"


def _f(cfg, sid, name, part) -> Path:
    return Path(f"{prefix(cfg, sid, name)}{part}")


def flair_to_t1(cfg: Config, sid: str) -> Chain:
    return [(_f(cfg, sid, "flair_to_t1", AFFINE), False)]


def t1_to_flair(cfg: Config, sid: str) -> Chain:
    return [(_f(cfg, sid, "flair_to_t1", AFFINE), True)]


def t1_to_mni(cfg: Config, sid: str) -> Chain:
    return [(_f(cfg, sid, "t1_to_mni", WARP), False), (_f(cfg, sid, "t1_to_mni", AFFINE), False)]


def mni_to_t1(cfg: Config, sid: str) -> Chain:
    return [(_f(cfg, sid, "t1_to_mni", AFFINE), True), (_f(cfg, sid, "t1_to_mni", INVERSE_WARP), False)]


def mni_to_flair(cfg: Config, sid: str) -> Chain:
    return t1_to_flair(cfg, sid) + mni_to_t1(cfg, sid)


def flair_to_mni(cfg: Config, sid: str) -> Chain:
    return t1_to_mni(cfg, sid) + flair_to_t1(cfg, sid)


def fa_to_mni(cfg: Config, sid: str) -> Chain:
    return [(_f(cfg, sid, "fa_to_mni", WARP), False), (_f(cfg, sid, "fa_to_mni", AFFINE), False)]


def mni_to_fa(cfg: Config, sid: str) -> Chain:
    return [(_f(cfg, sid, "fa_to_mni", AFFINE), True), (_f(cfg, sid, "fa_to_mni", INVERSE_WARP), False)]


def flair_to_fa(cfg: Config, sid: str) -> Chain:
    return mni_to_fa(cfg, sid) + flair_to_mni(cfg, sid)


def chain_ready(chain: Chain) -> bool:
    return all(path.is_file() for path, _ in chain)


def chain_mtime(chain: Chain) -> float:
    return max(path.stat().st_mtime for path, _ in chain)


def apply(chain: Chain, fixed: Path, moving: Path, out: Path, interpolator: str = "linear") -> Path:
    """Resample `moving` onto `fixed`'s grid through a chain of transforms."""
    import ants

    warped = ants.apply_transforms(
        fixed=ants.image_read(str(fixed)), moving=ants.image_read(str(moving)),
        transformlist=[str(p) for p, _ in chain], whichtoinvert=[inv for _, inv in chain],
        interpolator=interpolator,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(warped, str(out))
    return out


def deterministic(cfg: Config) -> None:
    """ANTs gives the same answer twice only with one thread and a fixed seed.

    Without this a registration samples the images at random, and a rerun moves the
    tracts by a voxel or so, which was enough to shift a tract's lesion load by a
    third in the earlier pipeline.
    """
    from ants import config as ants_config

    ants_config.set_ants_deterministic(True, cfg.registration.seed)
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"

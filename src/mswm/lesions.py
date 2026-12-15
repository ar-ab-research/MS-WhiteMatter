"""Lesions on the T2 FLAIR, their size and count, and the T1 black holes among them.

MindGlide (Goebl et al. 2025) segments the FLAIR into 19 labels, one of which is
lesion. It also gives the cortical grey matter that the black-hole rule needs. With
lesions.method set to masks, a lesion mask supplied beside the FLAIR replaces
MindGlide's lesion label; the tissue labels still come from MindGlide.

Everything here is measured on the FLAIR's own voxels. Nothing is resampled except
the T1, which is brought onto the FLAIR's grid to read its intensity in each lesion.
"""
from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from mswm import space
from mswm.config import Config
from mswm.errors import PipelineError

SEG_FILE = "seg.nii.gz"                  # every MindGlide label, on the FLAIR's grid
LESION_FILE = "lesion.nii.gz"            # the lesion mask after the size filter
BLACK_HOLE_FILE = "black_holes.nii.gz"
T1_ON_FLAIR = "t1_on_flair.nii.gz"
LESIONS_JSON = "lesions.json"

LESION_LABEL = 18
WHITE_MATTER_LABEL = 13
# frontal, limbic, parietal and occipital grey matter, and the temporal lobe
CORTEX_LABELS = (7, 14, 15, 16, 17)

# 26-connectivity: voxels touching by a face, an edge or a corner are one lesion
_STRUCTURE = np.ones((3, 3, 3), dtype=bool)


class SegmentationError(PipelineError):
    """MindGlide could not segment a scan, or a supplied mask does not fit it."""


def clean_lesions(mask: np.ndarray, voxel_mm3: float, min_mm3: float) -> tuple[np.ndarray, int]:
    """Drop connected components smaller than min_mm3. Returns (mask, lesion count)."""
    from scipy import ndimage

    labels, n = ndimage.label(mask, structure=_STRUCTURE)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool), 0
    sizes = np.bincount(labels.ravel(), minlength=n + 1) * voxel_mm3
    keep = sizes >= min_mm3
    keep[0] = False
    return keep[labels], int(keep.sum())


def black_holes(lesion: np.ndarray, t1: np.ndarray, cortex: np.ndarray, voxel_mm3: float,
                min_mm3: float, ratio: float = 1.0) -> tuple[np.ndarray, float]:
    """Lesion voxels that are dark on the T1. Returns (mask, the intensity cut-off).

    A black hole is a lesion that is hypointense on T1, at or below the signal of grey
    matter. Here a lesion voxel counts when its T1 intensity is at most `ratio` times
    the median T1 intensity of cortical grey matter, and the voxels that pass are
    cleaned of specks the same way lesions are.
    """
    cortex_values = t1[cortex & (t1 > 0)]
    if cortex_values.size < 100 or not lesion.any():
        return np.zeros(lesion.shape, dtype=bool), float("nan")
    cut = float(np.median(cortex_values)) * ratio
    dark = lesion & (t1 <= cut)
    mask, _ = clean_lesions(dark, voxel_mm3, min_mm3)
    return mask, cut


# set in each worker when several subjects run at once, so that only one of them
# segments on the GPU at a time. two models on one 8 GB card spill into shared memory
# and both slow to a crawl
_GPU_LOCK = None


def share_gpu_lock(lock) -> None:
    global _GPU_LOCK
    _GPU_LOCK = lock


def gpu_drives_display() -> bool:
    """True on Windows when the NVIDIA card also runs the screen (WDDM).

    Windows resets such a card if it stays busy for about two seconds. During long
    segmentation runs that reset can fail and take the whole machine down (bugcheck
    0x116, VIDEO_TDR_FAILURE), so "auto" does not use it.
    """
    if sys.platform != "win32" or shutil.which("nvidia-smi") is None:
        return False
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=display_active,driver_model.current",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return True  # can't tell, so play safe
    return any("Enabled" in line or "WDDM" in line for line in out.splitlines())


def resolve_device(device: str) -> str:
    """auto means the GPU only where it is safe to keep it busy; cpu and cuda are taken as given."""
    if device == "auto" and gpu_drives_display():
        return "cpu"
    return device


def run_mindglide(image: Path, out: Path, device: str = "auto", sw_batch_size: int = 4) -> None:
    """Segment one scan. On a memory error, retry with the smallest batch, then on CPU."""
    import mindglide

    out.parent.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    attempts = [(device, sw_batch_size)]
    if sw_batch_size > 1:
        attempts.append((device, 1))
    if device != "cpu":
        attempts.append(("cpu", 1))
    last = None
    with _GPU_LOCK if _GPU_LOCK is not None else contextlib.nullcontext():
        for dev, batch in attempts:
            try:
                mindglide.segment(str(image), str(out), device=dev, sw_batch_size=batch)
                _free_gpu()
                return
            except mindglide.UsageError as exc:
                raise SegmentationError(f"{image}: {exc}") from exc
            except Exception as exc:  # noqa: BLE001  torch reports GPU faults under several types
                last = exc
                _free_gpu()
                text = str(exc).lower()
                if "memory" not in text and "cuda" not in text:
                    break
    raise SegmentationError(f"{image}: MindGlide failed ({last})")


def _free_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def _voxel_mm3(img) -> float:
    return float(abs(np.linalg.det(img.affine[:3, :3])))


def same_voxel_grid(a, b) -> bool:
    """Same shape, voxel size and orientation, with origins at most one voxel apart.

    Masks drawn in another program often put the origin half a voxel away from the
    image's (a centre-versus-corner difference in how the header was written; the
    Open MS consensus masks do this). They are still the image's voxels, so they are
    compared by voxel index and a sub-voxel origin difference is accepted.
    """
    if a.shape[:3] != b.shape[:3]:
        return False
    if not np.allclose(a.affine[:3, :3], b.affine[:3, :3], atol=1e-3):
        return False
    shift = np.linalg.solve(a.affine[:3, :3], a.affine[:3, 3] - b.affine[:3, 3])
    return bool((np.abs(shift) <= 1.0).all())


def _supplied_mask(path: Path, flair_img) -> np.ndarray:
    import nibabel as nib

    img = nib.load(str(path))
    if not same_voxel_grid(img, flair_img):
        raise SegmentationError(f"{path}: the lesion mask is not on the FLAIR's grid")
    return np.asarray(img.dataobj).reshape(img.shape[:3]) > 0.5


def segment(sid: str, flair: Path, cfg: Config, lesion_mask: Path | None = None,
            force: bool = False) -> dict:
    """Run MindGlide on the FLAIR if needed. Writes the label image and the lesion mask.

    The model run is cached per scan. The lesion numbers are recomputed every time,
    since they are cheap and depend on settings that can change.
    """
    import nibabel as nib

    folder = space.anat_dir(cfg, sid)
    seg_path = folder / SEG_FILE
    fresh = seg_path.is_file() and seg_path.stat().st_mtime >= Path(flair).stat().st_mtime
    ran = False
    if force or not fresh:
        run_mindglide(Path(flair), seg_path, cfg.lesions.device, cfg.lesions.sw_batch_size)
        ran = True
    img = nib.load(str(seg_path))
    seg = np.asarray(img.dataobj).astype(np.int16)
    voxel = _voxel_mm3(img)
    if cfg.lesions.method == "masks":
        if lesion_mask is None:
            raise SegmentationError(f"{sid}: lesions.method is masks but no lesion mask was found "
                                    "beside the FLAIR (name it with lesion in the file name)")
        raw = _supplied_mask(lesion_mask, nib.load(str(flair)))
    else:
        raw = seg == LESION_LABEL
    mask, count = clean_lesions(raw, voxel, cfg.lesions.min_lesion_mm3)
    # written only when it changed: the registrations are cached against this file's date
    target = folder / LESION_FILE
    if force or ran or not target.is_file() or not np.array_equal(np.asarray(nib.load(str(target)).dataobj) > 0, mask):
        out = nib.Nifti1Image(mask.astype(np.uint8), img.affine)
        out.set_data_dtype(np.uint8)
        nib.save(out, str(target))
    return {
        "lesion_volume_ml": float(mask.sum() * voxel / 1000),
        "lesion_count": count,
        "lesion_volume_unfiltered_ml": float(raw.sum() * voxel / 1000),
        "lesion_source": "supplied mask" if cfg.lesions.method == "masks" else "MindGlide on FLAIR",
        "flair_voxel_mm3": voxel,
        "segmented_now": ran,
    }


def measure_black_holes(sid: str, t1: Path, flair: Path, cfg: Config) -> dict:
    """T1 black holes inside the FLAIR lesions. Needs the FLAIR-to-T1 registration."""
    import nibabel as nib

    folder = space.anat_dir(cfg, sid)
    t1_on_flair = folder / T1_ON_FLAIR
    chain = space.t1_to_flair(cfg, sid)
    if not t1_on_flair.is_file() or t1_on_flair.stat().st_mtime < space.chain_mtime(chain):
        space.apply(chain, flair, t1, t1_on_flair, interpolator="linear")
    seg_img = nib.load(str(folder / SEG_FILE))
    seg = np.asarray(seg_img.dataobj).astype(np.int16)
    lesion = np.asarray(nib.load(str(folder / LESION_FILE)).dataobj) > 0
    t1_values = np.asarray(nib.load(str(t1_on_flair)).dataobj, dtype=np.float32).reshape(seg.shape)
    voxel = _voxel_mm3(seg_img)
    mask, cut = black_holes(lesion, t1_values, np.isin(seg, CORTEX_LABELS), voxel,
                            cfg.lesions.min_lesion_mm3, cfg.lesions.black_hole_ratio)
    out = nib.Nifti1Image(mask.astype(np.uint8), seg_img.affine)
    out.set_data_dtype(np.uint8)
    nib.save(out, str(folder / BLACK_HOLE_FILE))
    wm = t1_values[(seg == WHITE_MATTER_LABEL) & ~lesion]
    return {
        "black_hole_volume_ml": float(mask.sum() * voxel / 1000),
        "black_hole_pct_of_lesion": float(100 * mask.sum() / lesion.sum()) if lesion.any() else float("nan"),
        # the cut-off over normal-appearing white matter: near 0.6 to 0.8 on a good MPRAGE
        "black_hole_cutoff_vs_nawm": float(cut / np.median(wm)) if wm.size and np.isfinite(cut) else float("nan"),
    }


def write_json(sid: str, cfg: Config, numbers: dict) -> None:
    folder = space.anat_dir(cfg, sid)
    (folder / LESIONS_JSON).write_text(json.dumps(numbers, indent=2), encoding="utf-8")

"""Find each subject's scans and line them up with the tables.

One folder per subject under paths.scans_dir. The folder name is the subject ID.
Inside it, at any depth (a BIDS layout with anat/ and dwi/ works as it is):

    a T1-weighted image     name holds T1w, T1, MPRAGE, SPGR or BRAVO
    a T2 FLAIR image        name holds FLAIR
    a diffusion series      name holds dwi or dti, with .bval and .bvec files beside it
    a lesion mask           optional, name holds lesion or consensus. only read when
                            lesions.method is masks, and must be on the FLAIR's grid

A folder of DICOM files is converted with dcm2niix first, once, into the subject's
local output folder. Whatever a subject lacks decides which questions it enters: a
subject with no diffusion scan still has lesion numbers, and the other way round.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from mswm.errors import PipelineError


class InputError(PipelineError):
    """The scans folder cannot be read unambiguously, or a scan is unusable."""


_NIFTI = re.compile(r"\.nii(\.gz)?$", re.IGNORECASE)
_SIDECARS = {"bval": (".bval", ".bvals"), "bvec": (".bvec", ".bvecs")}
_KINDS = {
    "flair": re.compile(r"flair", re.IGNORECASE),
    "lesion_mask": re.compile(r"lesion|consensus", re.IGNORECASE),
    "dwi": re.compile(r"(^|[^a-z])(dwi|dti|diff)", re.IGNORECASE),
    "t1": re.compile(r"(^|[^a-z0-9])(t1w?|mprage|mp-rage|mp2rage|spgr|bravo)([^a-z0-9]|$)", re.IGNORECASE),
}
# contrast-enhanced T1s are not the scan the black holes and the registration expect
_NOT_T1 = re.compile(r"gad|gd|post|contrast|\bce\b|t1wks|_ks", re.IGNORECASE)
_DICOM_SUFFIXES = (".dcm", ".ima")


@dataclass(frozen=True)
class DwiScan:
    """One diffusion scan: the 4D image and the two text files that describe it."""
    image: Path
    bval: Path
    bvec: Path

    def newest(self) -> float:
        return max(p.stat().st_mtime for p in (self.image, self.bval, self.bvec))


@dataclass(frozen=True)
class Subject:
    sid: str
    t1: Path | None = None
    flair: Path | None = None
    dwi: DwiScan | None = None
    lesion_mask: Path | None = None

    @property
    def has_anat(self) -> bool:
        return self.t1 is not None and self.flair is not None


def _stem(path: Path) -> str:
    return _NIFTI.sub("", path.name)


def _is_nifti(path: Path) -> bool:
    return path.is_file() and bool(_NIFTI.search(path.name))


def _sidecar(image: Path, kind: str) -> Path | None:
    for suffix in _SIDECARS[kind]:
        candidate = image.with_name(_stem(image) + suffix)
        if candidate.is_file():
            return candidate
    return None


def classify(path: Path) -> str | None:
    """Which kind of scan a file is, from its name. None for anything else."""
    name = _stem(path)
    if _KINDS["lesion_mask"].search(name):
        return "lesion_mask"
    if _KINDS["flair"].search(name):
        return "flair"
    if _KINDS["dwi"].search(name) or (_sidecar(path, "bval") and _sidecar(path, "bvec")):
        return "dwi"
    if _KINDS["t1"].search(name) and not _NOT_T1.search(name):
        return "t1"
    return None


def _is_dicom(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() in _DICOM_SUFFIXES:
        return True
    if path.suffix:
        return False
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def convert_dicom(folder: Path, out: Path) -> list[Path]:
    """Run dcm2niix over a subject's folder, once. Returns the NIfTI files it wrote."""
    done = out / ".converted"
    if not done.is_file():
        # beside this python first, so it works in a venv that was never activated
        exe = shutil.which("dcm2niix", path=str(Path(sys.executable).parent)) or shutil.which("dcm2niix")
        if exe is None:
            raise InputError("DICOM files found but dcm2niix is not installed (pip install dcm2niix)")
        out.mkdir(parents=True, exist_ok=True)
        # %p is the protocol name, which is what the files are then recognised by
        result = subprocess.run([exe, "-z", "y", "-b", "y", "-f", "%p_%s", "-o", str(out), str(folder)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            raise InputError(f"{folder}: dcm2niix failed\n{result.stderr.strip()[-800:]}")
        done.write_text("ok", encoding="utf-8")
    return sorted(p for p in out.iterdir() if _is_nifti(p))


def _pick(sid: str, kind: str, found: list[Path]) -> Path | None:
    if not found:
        return None
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise InputError(f"{sid}: more than one {kind} image ({names}). keep one, or rename the others")
    return found[0]


def _subject(sid: str, images: list[Path]) -> Subject:
    by_kind: dict[str, list[Path]] = {}
    for p in images:
        kind = classify(p)
        if kind:
            by_kind.setdefault(kind, []).append(p)
    dwi = None
    dwi_image = _pick(sid, "diffusion", by_kind.get("dwi", []))
    if dwi_image is not None:
        bval, bvec = _sidecar(dwi_image, "bval"), _sidecar(dwi_image, "bvec")
        if not (bval and bvec):
            raise InputError(f"{dwi_image}: no .bval and .bvec beside it. a diffusion scan needs "
                             "its b-values and b-vectors, which dcm2niix writes next to the image")
        dwi = DwiScan(dwi_image, bval, bvec)
    return Subject(sid, t1=_pick(sid, "T1", by_kind.get("t1", [])),
                   flair=_pick(sid, "FLAIR", by_kind.get("flair", [])), dwi=dwi,
                   lesion_mask=_pick(sid, "lesion mask", by_kind.get("lesion_mask", [])))


def discover(scans_dir: Path, converted_dir: Path | None = None) -> dict[str, Subject]:
    """Subject ID to its scans, sorted by ID. A folder with no recognisable scan is skipped."""
    scans_dir = Path(scans_dir)
    if not scans_dir.is_dir():
        raise InputError(f"not a folder: {scans_dir}")
    found = {}
    for entry in sorted(scans_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        files = [p for p in entry.rglob("*") if p.is_file()]
        images = [p for p in files if _is_nifti(p)]
        if converted_dir is not None and any(_is_dicom(p) for p in files):
            images += convert_dicom(entry, Path(converted_dir) / entry.name / "nifti")
        subject = _subject(entry.name, images)
        if subject.t1 or subject.flair or subject.dwi:
            found[entry.name] = subject
    return found


def check_image(path: Path, ndim: int) -> dict:
    """Header checks. Returns shape and voxel size, or raises InputError."""
    import nibabel as nib
    import numpy as np

    try:
        img = nib.load(str(path))
    except Exception as exc:  # noqa: BLE001  nibabel raises several unrelated types
        raise InputError(f"{path}: not a readable NIfTI ({exc})") from exc
    shape = tuple(int(s) for s in img.shape)
    if ndim == 3 and not (len(shape) == 3 or (len(shape) == 4 and shape[3] == 1)):
        raise InputError(f"{path}: expected a single 3D volume, shape is {shape}")
    if ndim == 4 and (len(shape) != 4 or shape[3] < 7):
        raise InputError(f"{path}: expected a 4D diffusion series, shape is {shape}")
    affine = np.asarray(img.affine, dtype=float)
    if not np.isfinite(affine).all() or abs(float(np.linalg.det(affine[:3, :3]))) < 1e-6:
        raise InputError(f"{path}: the affine is not usable")
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if min(zooms) <= 0 or max(zooms) > 10:
        raise InputError(f"{path}: voxel size {zooms} mm is not plausible")
    return {"shape": shape, "voxel_mm": zooms}


def match_ids(scans: set[str], clinical: set[str], fc: set[str]) -> dict[str, list[str]]:
    """Who is where. Every scan is processed; the tables decide who enters which test."""
    return {
        "scan_without_clinical": sorted(scans - clinical),
        "clinical_without_scan": sorted(clinical - scans),
        "fc_without_scan": sorted(fc - scans),
        "complete": sorted(scans & clinical & fc),
    }

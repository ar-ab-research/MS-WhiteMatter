"""Reference images: the MNI152 T1, the FMRIB58 FA template and skeleton, and two JHU atlases.

All of them ship with FSL under FSL's licence, which allows non-commercial use only.
They are downloaded into the local cache on first use and are never part of this
repository. They share one grid, FSL's 1 mm MNI152 space, so one registration per
subject reaches every one of them.

Atlas labels are found by the names in each atlas's own xml, not by fixed numbers.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from mswm.config import Config
from mswm.download import fetch
from mswm.errors import PipelineError

ATLASES_URL = "https://git.fmrib.ox.ac.uk/fsl/data_atlases/-/raw/master"
STANDARD_URL = "https://git.fmrib.ox.ac.uk/fsl/data_standard/-/raw/master"

FILES = {
    "mni_t1": (STANDARD_URL, "MNI152_T1_1mm.nii.gz"),
    "mni_mask": (STANDARD_URL, "MNI152_T1_1mm_brain_mask.nii.gz"),
    "fa_template": (STANDARD_URL, "FMRIB58_FA_1mm.nii.gz"),
    "skeleton": (STANDARD_URL, "FMRIB58_FA-skeleton_1mm.nii.gz"),
    "tracts": (ATLASES_URL, "JHU/JHU-ICBM-tracts-maxprob-thr25-1mm.nii.gz"),
    "tracts_xml": (ATLASES_URL, "JHU-tracts.xml"),
    "labels": (ATLASES_URL, "JHU/JHU-ICBM-labels-1mm.nii.gz"),
    "labels_xml": (ATLASES_URL, "JHU-labels.xml"),
}
# FMRIB58 stores FA times 10000
FA_TEMPLATE_SCALE = 10000.0

NOTICE = (
    "Downloading reference images from FSL: the MNI152 T1, the FMRIB58 FA template and\n"
    "skeleton, the JHU white matter tractography atlas and the JHU ICBM-DTI-81 white matter\n"
    "labels (Hua et al. 2008; Wakana et al. 2007; Mori et al. 2005). They are released under\n"
    "the FSL licence, non-commercial use only, and stay in the local cache."
)
ATLAS_NAMES = {"tracts": "JHU white matter tractography atlas",
               "labels": "JHU ICBM-DTI-81 white matter labels"}


class AtlasError(PipelineError):
    """The atlas is missing a label, or could not be read."""


def paths(cfg: Config, log=print) -> dict[str, Path]:
    """Local path of every reference file, downloading the missing ones."""
    folder = cfg.paths.cache_dir / "fsl"
    out = {key: folder / Path(remote).name for key, (_, remote) in FILES.items()}
    missing = [key for key, p in out.items() if not p.is_file()]
    if missing:
        log(NOTICE)
        for key in missing:
            base, remote = FILES[key]
            fetch(f"{base}/{remote}", out[key])
    return out


def read_label_names(xml_path: Path) -> dict[str, int]:
    """Label name to its value in the label image.

    The tractography atlas numbers its tracts from 0 in the xml and keeps 0 for
    background in the image, so a tract's voxels carry its index plus one. The
    ICBM-DTI-81 xml lists background itself as index 0, so there index and value agree.
    """
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise AtlasError(f"{xml_path}: not a readable atlas description ({exc})") from exc
    entries = [((label.text or "").strip(), int(label.attrib["index"])) for label in root.iter("label")]
    if not entries:
        raise AtlasError(f"{xml_path}: no labels found")
    offset = 0 if any(index == 0 and name.lower() == "unclassified" for name, index in entries) else 1
    return {name: index + offset for name, index in entries if name.lower() != "unclassified"}


def label_values(groups: dict[str, list[str]], names: dict[str, dict[str, int]]) -> dict[str, dict[str, list[int]]]:
    """For each group, the label values to pool in each atlas. Unknown names are an error.

    groups maps a tract name to entries such as "labels:Genu of corpus callosum".
    names maps an atlas key to that atlas's {label name: value}.
    """
    out = {}
    for group, wanted in groups.items():
        found: dict[str, list[int]] = {}
        for entry in wanted:
            atlas, _, label = entry.partition(":")
            table = names[atlas]
            if label not in table:
                raise AtlasError(f"{group}: {label!r} is not in the {ATLAS_NAMES[atlas]}. "
                                 f"available: {', '.join(sorted(table))}")
            found.setdefault(atlas, []).append(table[label])
        out[group] = found
    return out


def all_label_names(ref: dict[str, Path]) -> dict[str, dict[str, int]]:
    return {"tracts": read_label_names(ref["tracts_xml"]), "labels": read_label_names(ref["labels_xml"])}

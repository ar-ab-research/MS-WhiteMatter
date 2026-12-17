"""The public scans used to check the pipeline and to build the synthetic demo.

Open MS (Lesjak et al. 2018, CC-BY): 30 people with MS, each with a 3D FLAIR, a T1
and a lesion mask drawn by consensus of three raters. The raw scans are used, not
the co-registered ones, so the pipeline's own FLAIR-to-T1 registration is tested.

OpenNeuro ds000030 (CC0) and ds000221 (CC0): diffusion scans of healthy adults, 64
or 60 directions at b = 1000. Only the controls of ds000030 are used, and only scans
with 60 slices: about a tenth of that study's scans have 50, which stop above the
brainstem.
"""
from __future__ import annotations

from pathlib import Path

from mswm.download import fetch

OPENMS_URL = "https://raw.githubusercontent.com/muschellij2/open_ms_data/master/cross_sectional/raw"
OPENMS_FILES = ("FLAIR.nii.gz", "T1W.nii.gz", "consensus_gt.nii.gz")
OPENMS_IDS = [f"patient{i:02d}" for i in range(1, 31)]
OPENMS_CITATION = (
    "Lesjak Z, et al. A novel public MR image dataset of multiple sclerosis patients with lesion "
    "segmentations based on multi-rater consensus. Neuroinformatics 2018;16:51-63. "
    "doi:10.1007/s12021-017-9348-7. Licence: CC-BY."
)

OPENNEURO = "https://s3.amazonaws.com/openneuro.org"
DWI_SETS = {
    "ds000030": {
        "name": "UCLA Consortium for Neuropsychiatric Phenomics LA5c Study",
        "citation": ("Poldrack RA, et al. A phenome-wide examination of neural and cognitive function. "
                     "Scientific Data 2016;3:160110. doi:10.1038/sdata.2016.110. OpenNeuro ds000030. CC0."),
        "stem": "{sid}/dwi/{sid}_dwi",
        "subjects": ["sub-10321", "sub-10325", "sub-10329", "sub-10339", "sub-10340", "sub-10345",
                     "sub-10347", "sub-10356", "sub-10361", "sub-10365", "sub-10376", "sub-10377",
                     "sub-10388", "sub-10429", "sub-10438", "sub-10440", "sub-10448", "sub-10455",
                     "sub-10460", "sub-10471", "sub-10478", "sub-10487", "sub-10492", "sub-10506",
                     "sub-10517", "sub-10523", "sub-10524", "sub-10525", "sub-10527", "sub-10530",
                     "sub-10557", "sub-10565", "sub-10570", "sub-10575", "sub-10624"],
    },
    "ds000221": {
        "name": "MPI-Leipzig Mind-Brain-Body",
        "citation": ("Babayan A, et al. A mind-brain-body dataset of MRI, EEG, cognition, emotion, and "
                     "peripheral physiology in young and old adults. Scientific Data 2019;6:180308. "
                     "doi:10.1038/sdata.2018.308. OpenNeuro ds000221. CC0."),
        "stem": "{sid}/ses-01/dwi/{sid}_ses-01_dwi",
        "subjects": ["sub-010002", "sub-010003", "sub-010004"],
    },
}
DWI_SUFFIXES = (".nii.gz", ".bval", ".bvec")


def dwi_ids() -> list[str]:
    return [sid for spec in DWI_SETS.values() for sid in spec["subjects"]]


def dwi_credit(sid: str) -> str:
    for key, spec in DWI_SETS.items():
        if sid in spec["subjects"]:
            return f"OpenNeuro {key} ({spec['name']}), CC0"
    return ""


def fetch_openms(dest: Path, ids=None, log=print) -> list[str]:
    """dest/<patient>/{FLAIR,T1W,consensus_gt}.nii.gz. About 40 MB a patient."""
    ids = list(ids or OPENMS_IDS)
    for sid in ids:
        for name in OPENMS_FILES:
            target = Path(dest) / sid / name
            if not target.is_file():
                log(f"fetching  Open MS {sid}/{name}")
            fetch(f"{OPENMS_URL}/{sid}/{name}", target)
    return ids


def fetch_dwi(dest: Path, ids=None, log=print) -> list[str]:
    """dest/<subject>/dwi.{nii.gz,bval,bvec}. About 45 MB a subject."""
    wanted = list(ids or dwi_ids())
    for key, spec in DWI_SETS.items():
        for sid in spec["subjects"]:
            if sid not in wanted:
                continue
            for suffix in DWI_SUFFIXES:
                target = Path(dest) / sid / f"dwi{suffix}"
                if not target.is_file():
                    log(f"fetching  OpenNeuro {key} {sid}/dwi{suffix}")
                fetch(f"{OPENNEURO}/{key}/{spec['stem'].format(sid=sid)}{suffix}", target)
    return wanted

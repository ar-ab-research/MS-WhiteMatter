from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from mswm import config, fc, inputs, schemas
from mswm.errors import PipelineError

ROOT = Path(__file__).resolve().parents[1]


def touch_nifti(path: Path, shape=(4, 4, 4)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)), str(path))
    return path


@pytest.mark.parametrize("name, kind", [
    ("sub-01_FLAIR.nii.gz", "flair"), ("T2_FLAIR.nii", "flair"), ("T1w.nii.gz", "t1"),
    ("MPRAGE.nii.gz", "t1"), ("T1_gad.nii.gz", None), ("T1WKS.nii.gz", None),
    ("consensus_gt.nii.gz", "lesion_mask"), ("lesion_mask.nii.gz", "lesion_mask"),
    ("sub-01_dwi.nii.gz", "dwi"), ("notes.nii.gz", None),
])
def test_files_are_recognised_by_name(name, kind):
    assert inputs.classify(Path(name)) == kind


def test_discover_finds_each_subject_in_nested_folders(tmp_path):
    touch_nifti(tmp_path / "MSB-01" / "anat" / "FLAIR.nii.gz")
    touch_nifti(tmp_path / "MSB-01" / "anat" / "T1w.nii.gz")
    dwi = touch_nifti(tmp_path / "MSB-01" / "dwi" / "dwi.nii.gz", (4, 4, 4, 7))
    dwi.with_name("dwi.bval").write_text("0 1000 1000 1000 1000 1000 1000")
    dwi.with_name("dwi.bvec").write_text("\n".join(["0 1 0 0 1 1 0"] * 3))
    touch_nifti(tmp_path / "IOAB-02" / "dwi.nii.gz", (4, 4, 4, 7))
    (tmp_path / "IOAB-02" / "dwi.bval").write_text("0")
    (tmp_path / "IOAB-02" / "dwi.bvec").write_text("0\n0\n0")
    found = inputs.discover(tmp_path)
    assert set(found) == {"MSB-01", "IOAB-02"}
    assert found["MSB-01"].has_anat and found["MSB-01"].dwi is not None
    assert not found["IOAB-02"].has_anat and found["IOAB-02"].dwi is not None


def test_example_config_is_the_defaults():
    assert config.load(ROOT / "config.example.yaml").digest() == config.from_dict({}).digest()


def test_unknown_config_sections_are_refused():
    with pytest.raises(PipelineError):
        config.from_dict({"lesion": {"method": "masks"}})


def test_templates_match_the_schemas(tmp_path):
    written = schemas.write_templates(tmp_path)
    for path in written:
        assert path.read_text(encoding="utf-8") == (ROOT / "templates" / path.name).read_text(encoding="utf-8")


def clinical(tmp_path, **changes):
    rows = pd.DataFrame({"subject_id": ["a", "b"], "cohort": ["msbladder", "ioab"], "sex": ["female", "female"],
                         "age": [40, 50], "do_present": [1, None], "nbss_total": [20, None],
                         "diary_voids_per_day": [9.0, None], "diary_urgency_per_day": [3.0, None],
                         "diary_incontinence_per_day": [1.0, None]})
    for k, v in changes.items():
        rows[k] = v
    path = tmp_path / "clinical.csv"
    rows.to_csv(path, index=False)
    return path


def test_clinical_table_loads(tmp_path):
    table = schemas.load_clinical(clinical(tmp_path), config.from_dict({}))
    assert list(table["cohort"]) == ["msbladder", "ioab"]


def test_clinical_table_names_a_bad_cohort(tmp_path):
    with pytest.raises(schemas.SchemaError, match="cohort"):
        schemas.load_clinical(clinical(tmp_path, cohort=["ms", "ioab"]), config.from_dict({}))


def test_fc_change_is_full_minus_empty(tmp_path):
    path = tmp_path / "fc.csv"
    pd.DataFrame({"subject_id": ["a", "a"], "state": ["full", "empty"], "analysis": ["roi", "roi"],
                  "source": ["r1", "r1"], "target": ["r2", "r2"], "fc_z": [0.5, 0.2]}).to_csv(path, index=False)
    wide = schemas.fc_wide(schemas.load_fc(path))
    change = [c for c in wide.columns if c.startswith("fc__change__")]
    assert len(change) == 1
    assert wide[change[0]].iloc[0] == pytest.approx(0.3)


NETCC = """# 2  # Number of network ROIs
# 2  # Number of netcc matrices
# WITH_ROI_LABELS
     PAG      SMA     dACC
# CC
  1.0000  0.5000  0.2000
  0.5000  1.0000  0.1000
  0.2000  0.1000  1.0000
# FZ
  4.0000  0.5493  0.2027
  0.5493  4.0000  0.1003
  0.2027  0.1003  4.0000
"""


def test_netcc_matrices_become_rows(tmp_path):
    (tmp_path / "MSB-01_full_roi_000.netcc").write_text(NETCC)
    rows = fc.netcc_rows(tmp_path / "MSB-01_full_roi_000.netcc")
    assert len(rows) == 3          # pairs only, no diagonal for roi
    pag_sma = rows[(rows.source == "PAG") & (rows.target == "SMA")]
    assert pag_sma["fc_z"].iloc[0] == pytest.approx(0.5493)
    assert set(rows["state"]) == {"full"} and set(rows["subject_id"]) == {"MSB-01"}


def test_netcc_with_a_bad_name_is_refused(tmp_path):
    (tmp_path / "MSB-01_roi.netcc").write_text(NETCC)
    with pytest.raises(schemas.SchemaError):
        fc.netcc_rows(tmp_path / "MSB-01_roi.netcc")

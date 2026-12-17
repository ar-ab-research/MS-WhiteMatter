import nibabel as nib
import numpy as np
import pytest

from mswm import lesions, tracts


def test_small_specks_are_dropped_and_lesions_counted():
    mask = np.zeros((20, 20, 20), bool)
    mask[2:5, 2:5, 2:5] = True        # 27 voxels
    mask[10, 10, 10] = True           # 1 voxel
    mask[15:17, 15:17, 15:17] = True  # 8 voxels
    cleaned, n = lesions.clean_lesions(mask, voxel_mm3=1.0, min_mm3=3.0)
    assert n == 2
    assert cleaned.sum() == 35


def test_black_holes_are_the_dark_part_of_a_lesion():
    t1 = np.full((30, 30, 30), 100.0)
    cortex = np.zeros_like(t1, bool)
    cortex[:, :, :5] = True
    t1[cortex] = 60.0                 # cortical grey matter
    lesion = np.zeros_like(cortex)
    lesion[10:16, 10:16, 10:16] = True
    t1[10:13, 10:16, 10:16] = 40.0    # the dark half
    holes, cut = lesions.black_holes(lesion, t1, cortex, voxel_mm3=1.0, min_mm3=3.0)
    assert cut == pytest.approx(60.0)
    assert holes.sum() == 3 * 6 * 6
    assert not (holes & ~lesion).any()


def test_a_half_voxel_header_shift_is_the_same_grid():
    a = nib.Nifti1Image(np.zeros((4, 4, 4)), np.diag([0.5, 0.5, 0.8, 1]))
    shifted = np.diag([0.5, 0.5, 0.8, 1])
    shifted[:3, 3] = [0.25, 0.25, 0.4]
    assert lesions.same_voxel_grid(a, nib.Nifti1Image(np.zeros((4, 4, 4)), shifted))
    shifted[:3, 3] = [2.0, 0, 0]
    assert not lesions.same_voxel_grid(a, nib.Nifti1Image(np.zeros((4, 4, 4)), shifted))


def toy_atlas():
    labels = np.zeros((10, 10, 10), np.int16)
    labels[:5] = 1
    labels[5:] = 2
    return {"labels": labels, "tracts": np.zeros_like(labels)}


GROUPS = {"Left": {"labels": [1]}, "Both": {"labels": [1, 2]}}


def test_lesion_load_per_tract_and_head_size():
    lesion = np.zeros((10, 10, 10), bool)
    lesion[0:2, 0:5, 0:5] = True       # 50 voxels in label 1
    out = tracts.lesion_loads(toy_atlas(), lesion, GROUPS, voxel_mm3=2.0, head_scale=1.5)
    assert out["lesion_Left_ml"] == pytest.approx(0.1)
    assert out["lesion_Left_adj_ml"] == pytest.approx(0.15)
    assert out["lesion_Left_pct"] == pytest.approx(10.0)
    assert out["lesion_Both_pct"] == pytest.approx(5.0)


def test_integrity_with_and_without_the_lesion():
    fa = np.full((10, 10, 10), 0.5)
    md = np.full((10, 10, 10), 0.7)
    lesion = np.zeros((10, 10, 10), bool)
    lesion[0:2] = True
    fa[lesion] = 0.25
    md[lesion] = 1.2
    fa[9] = 0.1                         # below the FA floor
    out = tracts.integrity(toy_atlas(), fa, md, np.ones_like(lesion), GROUPS, 0.2, 10, lesion)
    assert out["fa_Left"] == pytest.approx((2 * 0.25 + 3 * 0.5) / 5)
    assert out["fa_Left_nawm"] == pytest.approx(0.5)
    assert out["md_Left_nawm"] == pytest.approx(0.7)
    assert out["fa_Both_allvox"] < out["fa_Both"]


def test_auto_device_skips_a_display_gpu(monkeypatch):
    monkeypatch.setattr(lesions, "gpu_drives_display", lambda: True)
    assert lesions.resolve_device("auto") == "cpu"
    assert lesions.resolve_device("cuda") == "cuda"
    monkeypatch.setattr(lesions, "gpu_drives_display", lambda: False)
    assert lesions.resolve_device("auto") == "auto"

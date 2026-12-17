import json

import numpy as np
import pytest

from mswm import datasafety, site, synthetic, viewer_export
from mswm.errors import PipelineError


def test_bytes_round_trip_to_the_viewers_scale():
    out = viewer_export.to_uint8(np.array([-1.0, 0.0, 0.5, 1.0, 2.0, np.nan]), white=1.0)
    assert list(out) == [0, 0, 128, 255, 255, 0]


def test_the_first_listed_tract_wins_an_overlap():
    labels = np.zeros((4, 1, 1), np.int16)
    labels[:2] = 1
    tracts_map = np.zeros_like(labels)
    tracts_map[1:3] = 5
    maps = {"labels": labels, "tracts": tracts_map}
    groups = {"ATR": {"tracts": [5]}, "IC": {"labels": [1]}}
    coded = viewer_export.coded_tracts(maps, groups, ["ATR", "IC"])
    assert list(coded.ravel()) == [2, 1, 1, 0]


def test_lesions_are_listed_largest_first():
    mask = np.zeros((20, 20, 20), bool)
    mask[1:3, 1:3, 1:3] = True
    mask[10:15, 10:15, 10:15] = True
    found = viewer_export.lesion_list(mask)
    assert [round(x["ml"] * 1000) for x in found] == [125, 8]
    assert mask[tuple(found[0]["voxel"])]


def test_fc_rows_are_trimmed_to_the_ones_worth_listing():
    tests = [{"question": "rq1", "family": "f", "state": "full", "analysis": "roi", "exposure": "x",
              "role": "primary", "n": 20, "p": p, "q": min(p * 50, 1)} for p in np.linspace(0.0001, 0.9, 40)]
    tests.append({"question": "rq5", "family": "rq5 | FA", "state": None, "analysis": None, "p": 0.2})
    kept, families = viewer_export.trim_fc(tests)
    assert len([t for t in kept if t["question"] == "rq1"]) == viewer_export.FC_SHOWN
    assert any(t["question"] == "rq5" for t in kept)
    assert families[0]["tested"] == 40 and families[0]["passed"] == 1


def write_meta(folder, sid, synthetic_flag):
    (folder / sid).mkdir(parents=True)
    (folder / sid / "meta.json").write_text(json.dumps({"id": sid, "synthetic": synthetic_flag}))


def test_the_site_refuses_anything_not_synthetic(tmp_path):
    write_meta(tmp_path, "syn-ms01", True)
    write_meta(tmp_path, "MSB-001", False)
    site.check(tmp_path, ["syn-ms01"])
    with pytest.raises(PipelineError, match="MSB-001"):
        site.check(tmp_path, ["syn-ms01", "MSB-001"])
    (tmp_path / "summary.json").write_text(json.dumps({"synthetic": False}))
    with pytest.raises(PipelineError, match="group results"):
        site.check(tmp_path, ["syn-ms01"])


@pytest.mark.parametrize("path, blocked", [
    ("data/scans/MSB-001/FLAIR.nii.gz", True), ("outputs/shareable/group_summary.csv", True),
    ("demo/public/openms/patient01/T1W.nii.gz", True), (".claude/settings.json", True),
    ("notes/todo.md", True), ("config.yaml", True), ("anything.csv", True),
    ("templates/clinical_template.csv", False), ("src/mswm/stats.py", False), ("viewer/index.html", False),
])
def test_the_commit_check(path, blocked):
    assert (datasafety.check_path(path, 100) is not None) == blocked


def test_planted_lesions_lower_fa_and_raise_md():
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel

    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(30, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    bvals = np.r_[0, 0, np.full(30, 1000.0)]
    bvecs = np.vstack([[0, 0, 0], [0, 0, 0], dirs])
    gtab = gradient_table(bvals, bvecs=bvecs)
    # a white matter tensor along x: FA about 0.7
    d = np.diag([1.6e-3, 0.4e-3, 0.4e-3])
    signal = 1000 * np.exp(-bvals * np.einsum("vi,ij,vj->v", bvecs, d, bvecs))
    data = np.tile(signal, (6, 6, 6, 1)) + rng.normal(0, 5, (6, 6, 6, len(bvals)))
    weight = np.zeros((6, 6, 6))
    weight[:3] = 1.0
    planted = synthetic.plant(data, bvals, bvecs, weight, seed=1)
    fit = TensorModel(gtab).fit(planted)
    assert fit.fa[:3].mean() < fit.fa[3:].mean() - 0.15
    assert fit.md[:3].mean() > fit.md[3:].mean() * 1.3
    np.testing.assert_array_equal(planted[3:], data[3:].astype(np.float32))


def test_the_viewer_server_stays_inside_the_data_folder(tmp_path):
    from mswm import view

    handler = view._Handler.__new__(view._Handler)
    handler.data_dir = tmp_path / "viewer"
    handler.directory = str(view.VIEWER_DIR)
    assert handler.translate_path("/data/patient01/meta.json") == str((tmp_path / "viewer" / "patient01" / "meta.json").resolve())
    assert "__nothing__" in handler.translate_path("/data/../../secret.txt")


def test_worker_limit_and_memory_gate(monkeypatch):
    from mswm import resources

    monkeypatch.setattr(resources.os, "cpu_count", lambda: 20)
    assert resources.worker_limit("auto", 85, 100) == 17
    assert resources.worker_limit("auto", 85, 4) == 4
    assert resources.worker_limit(3, 85, 100) == 3
    gate = resources.MemoryGate(85)
    gate.per_worker = gate.limit * 2    # nothing could fit
    assert not gate.room_for_one([])
    gate.per_worker = 1
    assert gate.room_for_one([]) == (gate._psutil.virtual_memory().used + 1 <= gate.limit)
    # a subject that just started is counted at full size, one started long ago is not
    gate.per_worker = (gate.limit - gate._psutil.virtual_memory().used) * 0.6
    assert gate.room_for_one([0.0])
    assert not gate.room_for_one([resources.time.time()])


def test_workers_setting_accepts_auto():
    import pytest
    from mswm import config
    from mswm.config import ConfigError

    assert config.from_dict({"run": {"workers": "auto"}}).run.workers == "auto"
    assert config.from_dict({"run": {"workers": 4}}).run.workers == 4
    with pytest.raises(ConfigError):
        config.from_dict({"run": {"workers": "lots"}})
    with pytest.raises(ConfigError):
        config.from_dict({"run": {"max_memory_pct": 120}})


def test_site_notes_are_written_by_the_site_build_only():
    from mswm import site
    index = {"subjects": ["syn-ms01", "syn-ms02", "syn-ioab01"],
             "measurements": [{"id": "syn-ms01", "cohort": "msbladder"}, {"id": "syn-ms02", "cohort": "msbladder"},
                              {"id": "syn-ioab01", "cohort": "ioab"}]}
    text = site.about_text(index, ["syn-ms01"])
    assert "3 subjects (2 MSBladder, 1 iOAB)" in text and "scans of 1 subject are" in text
    assert "the results use all 3" in text
    row = {"test": "tbss_tfce", "status": "ok", "exposure": "MSBladder vs iOAB", "outcome": "skeleton FA, lower in MSBladder"}
    empty = {"tests": [{**row, "estimate": 0}, {**row, "estimate": 0}]}
    some = {"tests": [{**row, "estimate": 0}, {**row, "estimate": 12}]}
    every = {"tests": [{**row, "estimate": 3}]}
    assert site.tbss_note(empty).startswith("Why the maps are empty")
    assert "1 of the 1 maps" not in site.tbss_note(some)
    assert "MSBladder vs iOAB, FA, lower in MSBladder, has 12 significant voxels" in site.tbss_note(some)
    assert site.tbss_note(every) == "" and site.tbss_note({"tests": []}) == ""

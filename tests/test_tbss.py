import numpy as np
import pytest

from mswm import tbss


def chain(n):
    """A 1 x 1 x n line of voxels, each joined to the next."""
    return tbss.neighbours(np.ones((1, 1, n), bool))


def test_neighbours_of_a_line():
    coords, ptr, idx = chain(4)
    assert len(coords) == 4
    assert list(idx[ptr[0]:ptr[1]]) == [1]
    assert sorted(idx[ptr[1]:ptr[2]]) == [0, 2]


def test_tfce_of_a_lone_voxel_matches_the_integral():
    # one voxel of height v, cluster size 1 at every height: sum of h^2 dh, about v^3 / 3
    _, ptr, idx = tbss.neighbours(np.ones((1, 1, 1), bool))
    v = 3.0
    out = tbss.tfce(np.array([v]), ptr, idx, 2.0, 1.0, steps=2000)
    assert out[0] == pytest.approx(v ** 3 / 3, rel=0.01)


def test_tfce_by_hand_on_two_heights():
    # values 2 and 1 joined. with steps of 1 from the top (h = 2, then 1):
    # h=2: only voxel 0, size 1 -> 1 * 4 * dh. h=1: both, size 2 -> 2 * 1 * dh
    _, ptr, idx = chain(2)
    out = tbss._tfce_py(np.array([2.0, 1.0]), ptr, idx, 2.0, 1.0, 2)
    assert out[0] == pytest.approx(4 + 2)
    assert out[1] == pytest.approx(2)


def test_fast_tfce_matches_the_reference():
    rng = np.random.default_rng(3)
    mask = rng.random((8, 8, 8)) > 0.4
    _, ptr, idx = tbss.neighbours(mask)
    stat = rng.normal(0, 2, mask.sum())
    np.testing.assert_allclose(tbss.tfce(stat, ptr, idx), tbss._tfce_py(stat, ptr, idx, 2.0, 1.0, 100), rtol=1e-9)


def test_negative_values_get_nothing():
    _, ptr, idx = chain(3)
    assert (tbss.tfce(np.array([-1.0, -2.0, -3.0]), ptr, idx) == 0).all()


def toy_skeleton(n=30):
    coords, ptr, idx = tbss.neighbours(np.ones((1, 1, n), bool))
    flat = np.arange(n)
    return tbss.Skeleton(shape=(1, 1, n), affine=np.eye(4), voxels=flat, candidates=flat, owner=flat,
                         nbr_ptr=ptr, nbr_idx=idx)


def test_projection_takes_the_highest_fa_of_each_skeleton_voxel():
    skel = toy_skeleton(2)
    skel.candidates = np.array([0, 1, 2, 3])
    skel.owner = np.array([0, 0, 1, 1])
    fa = np.array([0.3, 0.5, 0.6, 0.2]).reshape(1, 1, 4)
    md = np.array([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4)
    p_fa, p_md = tbss.project(skel, fa, md)
    np.testing.assert_allclose(p_fa, [0.5, 0.6])
    np.testing.assert_allclose(p_md, [2.0, 3.0])


def test_permutation_finds_a_planted_effect_and_not_a_null():
    rng = np.random.default_rng(0)
    skel = toy_skeleton(30)
    n = 24
    group = np.repeat([0.0, 1.0], n // 2)
    y = rng.normal(0.45, 0.02, (n, 30))
    y[:, 5:15] += 0.03 * group[:, None]
    res = tbss.permutation_tfce(y, group, None, skel, n_perm=300, seed=1, log=lambda m: None)
    assert res["p_fwe_pos"][5:15].max() < 0.05
    assert res["p_fwe_pos"][20:].min() > 0.05
    assert res["p_fwe_neg"].min() > 0.05



def test_voxels_a_subject_does_not_cover_are_not_tested():
    rng = np.random.default_rng(2)
    skel = toy_skeleton(30)
    n = 24
    group = np.repeat([0.0, 1.0], n // 2)
    y = rng.normal(0.45, 0.02, (n, 30))
    # a strong difference at voxels 0 to 4, but one subject's scan does not reach voxels 0 to 2
    y[:, 0:5] += 0.05 * group[:, None]
    y[3, 0:3] = 0.0
    res = tbss.permutation_tfce(y, group, None, skel, n_perm=200, seed=1, log=lambda m: None)
    assert not res["covered"][0:3].any() and res["covered"][3:].all()
    assert (res["t"][0:3] == 0).all() and (res["p_fwe_pos"][0:3] == 1).all()
    assert res["p_fwe_pos"][3:5].max() < 0.05
    assert tbss.summarise_map(res, 0.05)["tested_voxels"] == 27

def test_a_nuisance_variable_is_adjusted_for():
    # y depends on age only, and age differs by group: without age the group looks real
    rng = np.random.default_rng(2)
    skel = toy_skeleton(20)
    group = np.repeat([0.0, 1.0], 15)
    age = group * 15 + rng.normal(50, 4, 30)
    y = 0.6 - 0.003 * age[:, None] + rng.normal(0, 0.004, (30, 20))
    naive = tbss.permutation_tfce(y, group, None, skel, 200, 1, log=lambda m: None)
    adjusted = tbss.permutation_tfce(y, group, age, skel, 200, 1, log=lambda m: None)
    assert naive["p_fwe_neg"].min() < 0.05
    assert adjusted["p_fwe_neg"].min() > 0.05

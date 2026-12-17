import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from mswm import stats


def test_fdr_and_holm_match_statsmodels():
    p = np.array([0.001, 0.02, 0.03, 0.2, 0.5, np.nan])
    ok = ~np.isnan(p)
    np.testing.assert_allclose(stats.fdr_bh(p)[ok], multipletests(p[ok], method="fdr_bh")[1])
    np.testing.assert_allclose(stats.holm(p)[ok], multipletests(p[ok], method="holm")[1])
    assert np.isnan(stats.holm(p)[-1])


def test_spearman_of_a_monotone_relation():
    x = np.arange(12.0)
    out = stats.spearman(x, x ** 3, n_boot=200)
    assert out["estimate"] == pytest.approx(1.0)
    assert out["p"] < 0.001


def test_spearman_skips_small_samples():
    out = stats.spearman([1, 2, 3], [3, 2, 1])
    assert out["status"].startswith("skipped")


def test_rank_biserial_when_the_groups_do_not_overlap():
    out = stats.mann_whitney([10, 11, 12, 13, 14, 15], [1, 2, 3, 4, 5, 6], n_boot=200)
    assert out["estimate"] == pytest.approx(1.0)
    assert out["shift"] == pytest.approx(9.0)


def test_adjusted_difference_recovers_the_group_coefficient():
    rng = np.random.default_rng(1)
    group = np.repeat([1, 0], 40)
    age = rng.normal(50, 10, 80)
    y = 0.5 - 0.03 * group + 0.002 * age + rng.normal(0, 0.005, 80)
    out = stats.adjusted_difference(y, group, age, n_boot=200)
    assert out["estimate"] == pytest.approx(-0.03, abs=0.004)
    assert out["ci_low"] < -0.03 < out["ci_high"]
    assert out["p"] < 0.001


def test_omnibus_and_quade_see_a_three_group_difference():
    rng = np.random.default_rng(4)
    groups = np.repeat(["a", "b", "c"], 15)
    age = rng.normal(45, 8, 45)
    y = np.select([groups == "a", groups == "b"], [0.40, 0.45], 0.50) + rng.normal(0, 0.01, 45)
    assert stats.omnibus(y, groups, age)["p"] < 0.001
    assert stats.quade_p(y, groups, age) < 0.001


def test_describe_withholds_small_groups():
    assert stats.describe([1.0, 2.0], min_cell_n=3)["suppressed"]
    assert not stats.describe([1.0, 2.0, 3.0], min_cell_n=3)["suppressed"]

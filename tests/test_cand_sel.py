import numpy as np
import pytest
from pyhough import cand_sel, gfh, physics


def test_robust_statistics_with_outlier():
    y = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    out = cand_sel.robstat(y, [0.25, 0.5])
    np.testing.assert_allclose(out, [3.0, 1 / 0.6745, 1.75, 28.0, 3.0, 3.0])


@pytest.fixture
def candidate_map():
    job = gfh.make_hm_job_struct(
        100.0, 110.0, 1.0, 100.0, 3.0, 0.5, np.array([1e-8, 3e-8, 8e-8]), 60000.0
    )
    job["gridx"] = np.sort(np.arange(100.0, 111.0) ** -2)[:-1]
    job["dx"] = np.diff(np.sort(np.arange(100.0, 111.0) ** -2))
    nx, nk = len(job["gridx"]), len(job["gridk"])
    y = np.ones((nx, nk)) + 0.01 * np.arange(nx * nk).reshape(nx, nk)
    y[2, 1] = 30.0
    y[3, 1] = 29.0
    y[7, 2] = 20.0
    job["MU"] = 2.0 + np.arange(nx * nk).reshape(nx, nk) / 100
    job["ST"] = np.full((nx, nk), 0.5)
    return y, job


@pytest.mark.parametrize("transpose", [False, True])
def test_global_ranking_coordinates_metadata_and_suppression(candidate_map, transpose):
    y, j = candidate_map
    c, info = cand_sel.select_cands_global(y.T if transpose else y, j, 2, min_sep=1)
    np.testing.assert_array_equal(c[5], [30, 20])
    assert info["ncand"] == 2
    np.testing.assert_array_equal(c[0], j["gridx"][[2, 7]])
    np.testing.assert_array_equal(c[3], j["gridk"][[1, 2]])
    np.testing.assert_allclose(c[13], c[0] ** (-1 / 2))
    np.testing.assert_allclose(c[14], c[3] * c[13] ** 3)
    np.testing.assert_array_equal(c[15], [j["MU"][2, 1], j["MU"][7, 2]])
    np.testing.assert_array_equal(c[16], [0.5, 0.5])


@pytest.mark.parametrize(
    "selector",
    [
        cand_sel.select_cands_auto,
        cand_sel.select_cands_2d,
        cand_sel.select_cands_transients_nonuni,
    ],
)
def test_local_candidate_algorithms_recover_loudest_pixel(candidate_map, selector):
    y, j = candidate_map
    c, info = selector(y, j, 3)
    assert c.shape[0] == 17
    best = c[:, np.argmax(c[5])]
    assert best[5] == 30.0
    assert best[0] == j["gridx"][2]
    assert best[3] == j["gridk"][1]
    assert best[15] == j["MU"][2, 1]
    assert best[16] == 0.5


def test_global_candidates_skip_nonfinite(candidate_map):
    y, j = candidate_map
    y[2, 1] = np.nan
    y[5, 0] = np.inf
    c, _ = cand_sel.select_cands_global(y, j, 2, min_sep=0)
    assert np.all(np.isfinite(c))
    assert c[5, 0] == 29.0


def test_coincidence_selects_highest_cr_inside_distance():
    c = np.zeros((17, 3))
    c[0] = [10.0, 11.0, 20.0]
    c[3] = [3.0, 4.0, 20.0]
    c[5] = [5.0, 8.0, 100.0]
    c[7] = c[12] = 1.0
    found, best, d, all_d, per_axis = cand_sel.coin_inj_cand(
        c, 10.0, 3.0, coin_dist=2.0
    )
    assert found and best[5] == 8.0
    assert d == pytest.approx(np.sqrt(2))
    np.testing.assert_allclose(all_d[:2], [0.0, np.sqrt(2)])
    np.testing.assert_array_equal(per_axis, [1.0, 1.0])
    found, best, d, _, _ = cand_sel.coin_inj_cand(c, 100.0, 100.0, coin_dist=2.0)
    assert not found and d > 2


@pytest.mark.parametrize("selector", [
    cand_sel.select_cands_global,
    cand_sel.select_cands_auto,
    cand_sel.select_cands_2d,
    cand_sel.select_cands_transients_nonuni,
])
def test_chirp_mass_parameter_sign(candidate_map, selector):
    y, j = candidate_map
    j["n"] = 11 / 3
    masses = np.array([0.02, 0.03, 0.04])
    j["gridk"] = physics.calc_k(masses)
    edges = np.sort(np.arange(100.0, 111.0) ** (1 - j["n"]))
    j["gridx"] = edges[:-1]
    j["dx"] = np.diff(edges)
    c, _ = selector(y, j, 3)
    best = c[:, np.argmax(c[5])]
    assert best[3] == j["gridk"][1]
    assert physics.calc_mc_with_k(best[3]) == pytest.approx(masses[1])
    assert best[14] == pytest.approx(best[3] * best[13] ** j["n"])

def test_matlab_strip_rounding_at_half_integer():
    # 49 x bins and 10 strips: MATLAB's 1-based boundary 25.5
    # rounds to 26 (zero-based 25); NumPy rint(24.5) gives 24.
    n = 11 / 3
    f = np.arange(71., 170., 2.)
    k = physics.calc_k(np.array([0.07, 0.08, 0.09]))
    job = gfh.make_hm_job_struct(71., 169., 0.5, 314., n, 0.5, k, 60000.)
    edges = np.sort(f ** (1 - n))
    job.update(gridx=edges[:-1], dx=np.diff(edges))
    y = np.repeat(np.arange(1., 50.)[:, None], len(k), axis=1)
    _, diagnostics = cand_sel.select_cands_transients_nonuni(y, job, 10)
    ix = [0, 5, 10, 15, 20, 25, 29, 34, 39, 44, 49]
    expected = [
        cand_sel.robstat(y[ix[max(i-1, 0)]:ix[min(i+2, 10)], 0])[:2]
        for i in range(10)
    ]
    np.testing.assert_allclose(diagnostics["robmed"], np.array(expected)[:, 0])
    np.testing.assert_allclose(diagnostics["robstd"], np.array(expected)[:, 1])

"""Undefined analytic CR pixels cannot affect candidate statistics or ranking."""
import unittest
import warnings
import numpy as np
from pyhough import cand_sel


def fixture():
    n = 11 / 3
    edges = np.sort(np.arange(71., 172.) ** (1 - n))
    job = dict(n=n, minf=71., maxf=171., gridk=np.array([1e-9, 2e-9, 3e-9]),
               dur=577., epoch=60000., df=1., gridx=edges[:-1],
               dx=np.diff(edges), frenh=1, MU=np.full((100, 3), 2.),
               ST=np.full((100, 3), 0.5))
    return np.ones((100, 3)), job


class TestInvalidCR(unittest.TestCase):
    def test_analytic_cr(self):
        counts = np.array([3., 2., 3., 2., 2., np.inf, 2., 2., 2., 2., 2.])
        mu = np.array([2., 2., 2., 2., 2., 2., np.nan, 2., 2., 2., 3.])
        st = np.array([.5, 0., 0., -1., np.nan, 1., 1., np.inf, -np.inf, 1., 1.])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cr = cand_sel.critical_ratio(counts, mu, st)
        np.testing.assert_array_equal(cr[[0, 9, 10]], [2., 0., -1.])
        assert np.isnan(cr[1:9]).all()

    def test_masked_peaks_and_local_statistics(self):
        cr, job = fixture()
        cr[1, 0] = 10.
        cr[8, 1] = 8.
        # Extremely loud but physically undefined; do not let either win.
        cr[1, 2] = 1e10
        job["ST"][1, 2] = 0.
        cr[8, 2] = np.inf
        cr[5, 0] = 1e10
        job["MU"][5, 0] = np.nan
        # Entire rows and entire strips have no valid pixels.
        job["ST"][10:40, :] = 0.
        cr[10:40, :] = 1e10
        cr[45, 1] = 12.
        cr[46, 0] = np.nan
        orig = cr.copy()
        candidates, info = cand_sel.select_cands_transients_nonuni(cr, job, 10)
        np.testing.assert_array_equal(cr, orig)
        assert info["ncand"] == 3
        np.testing.assert_array_equal(candidates[5, :3], [10., 8., 12.])
        np.testing.assert_array_equal(candidates[0, :3], job["gridx"][[1, 8, 45]])
        np.testing.assert_array_equal(candidates[16, :3], [.5, .5, .5])
        assert not np.any(candidates[:, 3:])
        valid = np.isfinite(cr) & np.isfinite(job["MU"]) & (job["ST"] > 0)
        np.testing.assert_array_equal(info["robst"], cand_sel.robstat(cr[valid]))
        assert np.isnan(info["robmed"][2])  # 3 adjacent strips are invalid
        assert info["robmed"][0] == 1.
        assert info["fap"] == 10 / cr.size

    def test_all_invalid_map_retains_padding_without_candidates(self):
        cr, job = fixture()
        job["ST"][:] = 0.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            candidates, info = cand_sel.select_cands_transients_nonuni(cr, job, 10)
        assert candidates.shape == (17, 10)
        assert not np.any(candidates)
        assert info["ncand"] == 0
        assert np.isnan(info["robst"]).all()
        assert np.isnan(info["robmed"]).all()
        assert np.isnan(info["robstd"]).all()

    def test_finite_map_without_analytic_background(self):
        cr, job = fixture()
        del job["MU"], job["ST"]
        cr[1, 0] = 10.
        cr[8, 1] = 8.
        cr[1, 2] = np.nan
        candidates, info = cand_sel.select_cands_transients_nonuni(cr, job, 10)
        assert info["ncand"] == 2
        np.testing.assert_array_equal(candidates[5, :2], [10., 8.])

"""MATLAB BinaryGFH selector: kcand counts strips, not the maximum peaks."""
import numpy as np
import unittest

from pyhough import cand_sel


def check_candidate_growth(n_primary, n_secondary):
    n = 11 / 3
    k = np.array([1e-9, 2e-9, 3e-9])
    job = dict(n=n, minf=71., maxf=171., gridk=k, dur=577., epoch=60000., df=1.)
    edges = np.sort(np.arange(71., 172.) ** (1 - n))
    job.update(gridx=edges[:-1], dx=np.diff(edges), frenh=1,
               MU=np.full((100, 3), 2.), ST=np.full((100, 3), 0.5))
    cr = np.ones((100, 3))
    expected_i, expected_cr = [], []
    for strip in range(n_primary):
        i = 10 * strip + 1
        cr[i, 0] = 10.
        expected_i.append(i)
        expected_cr.append(10.)
        if strip < n_secondary:
            i = 10 * strip + 8
            cr[i, 1] = 8.
            expected_i.append(i)
            expected_cr.append(8.)
    c, info = cand_sel.select_cands_transients_nonuni(cr, job, 10)
    count = n_primary + n_secondary
    assert info["ncand"] == count
    assert c.shape == (17, max(10, count))
    np.testing.assert_array_equal(c[0, :count], job["gridx"][expected_i])
    np.testing.assert_array_equal(c[5, :count], expected_cr)
    np.testing.assert_array_equal(c[15, :count], np.full(count, 2.))
    np.testing.assert_array_equal(c[16, :count], np.full(count, 0.5))
    assert not np.any(c[:, count:])
    assert info["fap"] == max(10, count) / cr.size


class TestMatlabCandidateGrowth(unittest.TestCase):
    def test_candidate_count_and_padding(self):
        for primary, secondary in [(3, 0), (10, 0), (10, 5), (10, 10)]:
            with self.subTest(primary=primary, secondary=secondary):
                check_candidate_growth(primary, secondary)


if __name__ == "__main__":
    unittest.main()

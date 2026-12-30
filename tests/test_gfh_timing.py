"""Time the compiled GFH steps against the NumPy versions they replaced (run with -s to see the times)."""

from time import perf_counter

import numpy as np
import pytest

from pyhough import gfh


def numpy_count(xx, tt_norm, slopes, edges, weights):
    """The loop over slopes from before `count_peaks`."""
    bin_edges = np.concatenate([edges, [np.inf]])
    return np.array([
        gfh.discretize_and_accumulate(xx, tt_norm, slope, bin_edges, len(edges) - 1, weights)
        for slope in slopes
    ])


def best_time(peaks, job, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        hmap, _ = gfh.LongT_GENERALIZED_fasthough_nonuni(peaks, job)
        times.append(perf_counter() - start)
    return min(times), hmap


@pytest.mark.parametrize("n_peaks, repeats", [(20, 300), (1_000, 100), (10_000, 20), (100_000, 5)])
def test_numba_map_matches_numpy(monkeypatch, n_peaks, repeats):
    rng = np.random.default_rng(0)
    epoch, dur = 60000.0, 2000.0
    peaks = np.vstack([
        epoch + rng.uniform(-dur / 2, dur / 2, n_peaks) / 86400,
        rng.uniform(150, 190, n_peaks),
        np.ones(n_peaks),
    ])
    gridk = np.linspace(2.6e-10, 2.8e-10, 100)
    job = gfh.make_hm_job_struct(150.0, 190.0, 4.0, dur, 11 / 3, 0.5, gridk, epoch)

    best_time(peaks, job, 1)  # compile
    numba_time, numba_map = best_time(peaks, job, repeats)
    monkeypatch.setattr(gfh, "count_peaks", numpy_count)
    numpy_time, numpy_map = best_time(peaks, job, repeats)

    print(f"\n{n_peaks} peaks: numpy {numpy_time * 1e3:.2f} ms, numba {numba_time * 1e3:.2f} ms, {numpy_time / numba_time:.1f}x faster")
    assert numpy_map.sum() > 0
    np.testing.assert_array_equal(numba_map, numpy_map)


def test_numba_expected_counts_match_numpy():
    # Same size as the default search in run_tcw_injection.py
    n, tfft, epoch = 11 / 3, 4.0, 60000.0
    freqs = 800 + np.arange(353) / tfft
    gridx = np.flip(freqs ** (1 - n))[:-1]
    gridk = np.linspace(8.6e-13, 1.8e-12, 743)
    info = {"tim": epoch + np.arange(-328, 328) * tfft / 2 / 86400, "freq_band": (800.0, 888.0)}
    p0 = np.full(656, 0.07)

    def run(func, pow_val, slopes):
        start = perf_counter()
        out = func(gridx, slopes, pow_val, tfft, info, epoch, p0)
        return perf_counter() - start, out

    compiled = gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids
    run(compiled, n - 1, gridk[:1])  # compile
    numba_time, numba_out = run(compiled, n - 1, gridk)
    numpy_time, numpy_out = run(gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n, gridk)

    print(f"\nexpected counts: numpy {numpy_time:.2f} s, numba {numba_time:.2f} s, {numpy_time / numba_time:.1f}x faster")
    assert numpy_out[0].sum() > 0
    np.testing.assert_allclose(numba_out, numpy_out, atol=1e-9)


def test_band_narrower_than_one_bin_is_empty():
    one = np.ones(1)
    # py_func checks array bounds, the compiled version does not
    assert gfh.count_peaks.py_func(one, one, np.zeros(2), one, one).shape == (2, 0)

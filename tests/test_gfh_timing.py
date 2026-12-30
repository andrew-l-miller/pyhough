"""Time the compiled Hough binning against the NumPy version it replaced (run with -s to see the times)."""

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

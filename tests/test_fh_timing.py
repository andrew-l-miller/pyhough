"""Compare the compiled FH with the NumPy reference (run pytest -s for timings)."""

from time import perf_counter

import numpy as np
import pytest

from pyhough import hm


def best_time(fn, args, repeats=3):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        hmap = fn(*args)
        times.append(perf_counter() - start)
    return min(times), hmap


@pytest.mark.parametrize("nfft,npeaks,nslopes", [
    (100, 20, 21), (300, 50, 51), (1000, 50, 101),
])
def test_numba_fh_matches_numpy(nfft, npeaks, nslopes):
    rng = np.random.default_rng(20261230)
    TFFT = 1800.
    epochs = 1e9 + np.arange(nfft) * TFFT / 2
    times = np.repeat(epochs, npeaks)
    peaks = 100 + (rng.integers(0, 1000, (nfft, npeaks))
                   + rng.uniform(-.3, .3, (nfft, npeaks))) / TFFT
    peaks.sort(axis=1)
    slopes = np.linspace(-1.e-8, 1.e-8, nslopes)
    args = (times, peaks.ravel(), TFFT, slopes, epochs[nfft // 2])

    hm.hfdf_hough_fast(*args)  # Compile before measuring warm calls.
    numba_time, numba_map = best_time(hm.hfdf_hough_fast, args)
    numpy_time, numpy_map = best_time(hm.hfdf_hough_numpy, args)
    assert hm._count_fh.signatures  # Ensure this exercised the compiled path.
    assert numpy_map.sum() > 0
    np.testing.assert_array_equal(numba_map, numpy_map)

    print(f"\n{nfft*npeaks} peaks: NumPy {numpy_time*1e3:.2f} ms, "
          f"Numba {numba_time*1e3:.2f} ms, {numpy_time/numba_time:.1f}x faster")

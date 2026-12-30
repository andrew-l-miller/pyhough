"""Reproduce the README's FH and GFH warm-call timing comparisons.

From a pyhough checkout:
    PYTHONPATH=src python docs/benchmarks/benchmark_hough_speedups.py
"""
import argparse
import platform
from time import perf_counter

import numba
import numpy as np

from pyhough import gfh, hm


def median_ms(run, repeats, expected=None):
    """Time calls, excluding any separate warm-up or comparison work."""
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        actual = run()
        elapsed.append(perf_counter() - start)
        if expected is not None:
            np.testing.assert_array_equal(actual, expected)
    return 1000 * np.median(elapsed)


def numpy_gfh_count(xx, tt_norm, slopes, edges, weights):
    """The optimized nonuniform GFH accumulator before Numba."""
    bin_edges = np.concatenate([edges, [np.inf]])
    return np.array([
        gfh.discretize_and_accumulate(
            xx, tt_norm, slope, bin_edges, len(edges) - 1, weights
        )
        for slope in slopes
    ])


def fh_benchmark(repeats):
    print("\nFH: Original Python vs vectorized NumPy vs Numba")
    print("| FFTs | Peaks | Slopes | Bins | Original (ms) | NumPy (ms) | "
          "Numba (ms) | Original/Numba | NumPy/Numba |")
    print("|" + "---:|" * 9)
    for nfft, npeaks, nslopes in [(300, 50, 51), (1000, 50, 101),
                                (2000, 100, 101)]:
        rng = np.random.default_rng(20261230)
        TFFT = 1800.
        epochs = 1e9 + np.arange(nfft) * TFFT / 2
        times = np.repeat(epochs, npeaks)
        peaks = 100 + (rng.integers(0, 1000, (nfft, npeaks))
                       + rng.uniform(-.3, .3, (nfft, npeaks))) / TFFT
        peaks.sort(axis=1)
        args = (times, peaks.ravel(), TFFT, np.linspace(-1.e-8, 1.e-8, nslopes),
                epochs[nfft // 2])

        expected = hm.hfdf_hough(*args)
        np.testing.assert_array_equal(hm.hfdf_hough_numpy(*args), expected)
        np.testing.assert_array_equal(hm.hfdf_hough_fast(*args), expected)

        a, b, c = [median_ms(lambda fn=fn: fn(*args), repeats, expected)
                   for fn in (hm.hfdf_hough, hm.hfdf_hough_numpy, hm.hfdf_hough_fast)]
        print(f"| {nfft} | {nfft*npeaks} | {nslopes} | {expected.shape[1]} | "
              f"{a:.2f} | {b:.2f} | {c:.2f} | {a/c:.1f}x | {b/c:.1f}x |",
              flush=True)


def gfh_benchmark(repeats):
    print("\nGFH: Original uniform-x vs vectorized nonuniform-x NumPy vs Numba")
    print("| FFTs | Peaks | Slopes | Legacy bins | Nonuniform bins | "
          "Original (ms) | NumPy (ms) | Numba (ms) | Original/Numba | NumPy/Numba |")
    print("|" + "---:|" * 10)
    compiled = gfh.count_peaks
    for nfft, npeaks in [(100, 20), (500, 20), (1000, 50)]:
        rng = np.random.default_rng(20261230)
        TFFT, epoch = 4., 60000.
        dur = nfft * TFFT / 2
        epochs = epoch + (np.arange(nfft) - (nfft - 1)/2) * TFFT / 2 / 86400
        # Group peaks by SFT, not one timestamp per peak. Use distinct
        # Fourier bins within an SFT, with small sub-bin frequency offsets.
        raw = np.array([rng.choice(160, npeaks, replace=False) for _ in epochs])
        freqs = 150 + (raw + .5 + rng.uniform(-.3, .3, raw.shape)) / TFFT
        freqs.sort(axis=1)
        peaks = np.vstack([np.repeat(epochs, npeaks), freqs.ravel(),
                           np.ones(freqs.size)])
        k = np.linspace(2.6e-10, 2.8e-10, 100)
        job = gfh.make_hm_job_struct(150., 190., TFFT, dur, 11/3, .5, k, epoch)

        def original():
            return gfh.hfdf_hough_transients(peaks, job.copy())[0]

        def nonuniform():
            return gfh.LongT_GENERALIZED_fasthough_nonuni(peaks, job.copy())[0]

        legacy = original()
        gfh.count_peaks = compiled
        expected = nonuniform()  # Warm the JIT.
        a = median_ms(original, repeats, legacy)
        try:
            gfh.count_peaks = numpy_gfh_count
            np.testing.assert_array_equal(nonuniform(), expected)
            b = median_ms(nonuniform, repeats, expected)
        finally:
            gfh.count_peaks = compiled
        c = median_ms(nonuniform, repeats, expected)

        print(f"| {nfft} | {peaks.shape[1]} | {len(k)} | {legacy.shape[1]} | "
              f"{expected.shape[1]} | {a:.2f} | {b:.2f} | {c:.2f} | "
              f"{a/c:.1f}x | {b/c:.1f}x |", flush=True)
    print("The uniform-x and nonuniform-x maps have different geometry and voting rules.")
    print("Exact equality is asserted only for the same nonuniform-x GFH algorithm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3,
                        help="Warm calls per implementation (default: 3)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
          f"Numba {numba.__version__} | {platform.machine()} | "
          f"{args.repeats} warm calls per case")
    fh_benchmark(args.repeats)
    gfh_benchmark(args.repeats)


if __name__ == "__main__":
    main()

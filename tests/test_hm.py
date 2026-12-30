import numpy as np
import pytest

from pyhough import hm


def test_spin_down_grid_covers_zero_and_has_expected_spacing():
    grid = hm.make_sd_grid(0.0, 1e-4)
    assert grid[0] == pytest.approx(-1e-3)
    np.testing.assert_allclose(np.diff(grid), 1e-4)
    assert np.min(abs(grid)) < 1e-12


def test_linear_track_peak_location():
    # Off-track frequencies establish the map boundaries. Frequency
    # f0=100.5 Hz, fdot=0.125 Hz/s, resolution=0.5 Hz.
    t = np.repeat(np.arange(8.0) * 4, 3)
    tr = 100.5 + 0.125 * t[::3]
    f = np.column_stack((np.full(8, 99.0), tr, np.full(8, 107.0))).ravel()
    k = np.array([-0.125, 0.0, 0.125, 0.25])
    counts = hm.hfdf_hough_fast(t, f, 2.0, k, 0.0)
    assert counts.shape == (4, 17)
    # Do not confuse stationary boundary peaks with our chirp:
    # verify the expected chirp pixel and alternative slopes at that pixel.
    assert counts[2, 3] >= 7
    assert counts[2, 3] > np.max(counts[[0, 1, 3], 3])


def test_fh_includes_last_time_group():
    t = np.repeat(np.arange(4.0), 2)
    f = np.tile([100.0, 102.0], 4)
    counts = hm.hfdf_hough_fast(t, f, 1.0, np.array([0.0]), 0.0)
    assert counts[0, 0] == 4


def test_fh_two_timestamp_groups():
    counts = hm.hfdf_hough_fast(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([100.0, 102.0, 100.0, 102.0]),
        1.0,
        np.array([0.0]),
        0.0,
    )
    assert counts[0, 0] == 2


def test_fh_upper_frequency_bin():
    t = np.repeat(np.arange(4.0), 2)
    f = np.tile([100.0, 102.0], 4)
    counts = hm.hfdf_hough_fast(t, f, 1.0, np.array([0.0]), 0.0)
    assert counts.shape[1] == 3


def test_fh_fast_matches_legacy_pixel_for_pixel():
    rng = np.random.default_rng(20261230)
    for TFFT in (0.5, 1.0, 2.0, 3.0, 4.0, 1800.0):
        for _ in range(10):
            epochs = 1e9 + np.cumsum(rng.integers(1, 8, 20)) * TFFT / 2
            times = np.repeat(epochs, rng.integers(1, 20, len(epochs)))
            peaks = 100 + rng.integers(0, 100, len(times)) / TFFT
            peaks += rng.uniform(-0.49, 0.49, len(peaks)) / TFFT
            slopes = np.r_[0., rng.uniform(-0.05, 0.05, 17) / TFFT]
            args = (times, peaks, TFFT, slopes, epochs[10])
            expected = hm.hfdf_hough(*args)
            np.testing.assert_array_equal(hm.hfdf_hough_numpy(*args), expected)
            np.testing.assert_array_equal(hm.hfdf_hough_fast(*args), expected)


def test_fh_fast_matches_legacy_on_ties_and_duplicate_votes():
    # At fdot=0.5, the second peak projects exactly halfway between bins.
    # Legacy round-to-even assigns that vote to the first frequency bin.
    args = (np.array([0., 1.]), np.array([100., 101.]), 1.,
            np.array([0.5]), 0.)
    np.testing.assert_array_equal(hm.hfdf_hough_fast(*args), [[2., 0.]])
    np.testing.assert_array_equal(hm.hfdf_hough_numpy(*args), hm.hfdf_hough(*args))
    np.testing.assert_array_equal(hm.hfdf_hough_fast(*args), hm.hfdf_hough(*args))

    # Unsorted and repeated peaks, clipped votes and consecutive time groups.
    args = (np.array([1., 1., 2., 2., 1., 1.]),
            np.array([100.2, 100., 100.2, 102., 101., 100.]), 1.,
            np.array([-10., 0., 0.5, 10.]), 0.)
    np.testing.assert_array_equal(hm.hfdf_hough_numpy(*args), hm.hfdf_hough(*args))
    np.testing.assert_array_equal(hm.hfdf_hough_fast(*args), hm.hfdf_hough(*args))

@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_fh_fast_preserves_other_dtypes(dtype, monkeypatch):
    # The compiled path is restricted to float64; preserve NumPy's
    # dtype-specific rounding and scalar promotion for other inputs.
    times = np.repeat(np.arange(8, dtype=dtype), 3)
    peaks = np.tile(np.array([100., 101., 102.]), 8).astype(dtype)
    slopes = np.array([-.5, 0., .5])
    args = (times, peaks, 3., slopes, 0.)

    def should_not_compile(*args):
        pytest.fail("Non-float64 input must use the NumPy reference")

    monkeypatch.setattr(hm, "_count_fh", should_not_compile)
    np.testing.assert_array_equal(hm.hfdf_hough_fast(*args),
                                  hm.hfdf_hough_numpy(*args))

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
    counts = hm.hfdf_hough(t, f, 2.0, k, 0.0)
    assert counts.shape == (4, 17)
    # Do not confuse stationary boundary peaks with our chirp:
    # verify the expected chirp pixel and alternative slopes at that pixel.
    assert counts[2, 3] >= 7
    assert counts[2, 3] > np.max(counts[[0, 1, 3], 3])


def test_fh_includes_last_time_group():
    t = np.repeat(np.arange(4.0), 2)
    f = np.tile([100.0, 102.0], 4)
    counts = hm.hfdf_hough(t, f, 1.0, np.array([0.0]), 0.0)
    assert counts[0, 0] == 4


def test_fh_two_timestamp_groups():
    counts = hm.hfdf_hough(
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
    counts = hm.hfdf_hough(t, f, 1.0, np.array([0.0]), 0.0)
    assert counts.shape[1] == 3

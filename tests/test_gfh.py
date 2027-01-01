import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pyhough import gfh


@pytest.mark.parametrize("n", [3.0, 5.0, 7.0, 11 / 3])
@pytest.mark.parametrize(
    "method", [gfh.LongT_GENERALIZED_fasthough, gfh.LongT_GENERALIZED_fasthough_nonuni]
)
def test_exact_power_law_track(method, n):
    # Reference at t=0 rather than start of peakmap; traces cover t<0 and t>0.
    t = np.linspace(-40.0, 40.0, 81)
    f0 = 104.27
    sign = 1 if n == 11 / 3 else -1
    k = 0.04 / f0**n
    f = (f0 ** (1 - n) - sign * (n - 1) * k * t) ** (1 / (1 - n))
    epoch = 60000.0
    p = np.vstack([epoch + t / 86400, f, np.ones_like(t)])
    gridk = k * np.array([0.1, 0.5, 1.0, 1.5, 2.0])
    job = gfh.make_hm_job_struct(100.0, 110.0, 8.0, 80.0, n, 0.5, gridk, epoch)
    m, info = method(p, job)
    assert m.shape == (len(gridk), len(info["gridx"]))
    row, col = np.unravel_index(np.argmax(m), m.shape)
    assert row == 2
    assert m[row, col] == len(t)
    # Nonuniform grid values are lower x edges, uniform are bin centres.
    x0 = f0 ** (1 - n)
    dx = np.broadcast_to(info["dx"], info["gridx"].shape)
    assert abs(info["gridx"][col] - x0) <= dx[col]
    assert np.all(m >= 0)
    np.testing.assert_array_equal(p[1], f)


def test_weighted_histogram_exact_edges_and_out_of_range():
    edges = np.array([0.0, 1.0, 3.0, 5.0, np.inf])
    x = np.array([-1.0, 0.0, 0.2, 1.0, 2.8, 3.0, 4.9, 5.0, 6.0])
    w = np.array([10.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 10.0])
    got = gfh.discretize_and_accumulate(x, np.zeros_like(x), 0.0, edges, 3, w)
    np.testing.assert_array_equal(got, [3.0, 7.0, 11.0])


def test_nonuniform_counts_match_independent_loop():
    x = np.array([0.2, 1.1, 2.7, 4.8])
    t = np.array([0.0, 0.5, 1.0, 2.0])
    k = np.array([-0.1, 0.0, 0.12])
    edges = np.array([0.0, 1.0, 3.0, 5.0])
    weights = np.array([1.0, 2.0, 4.0, 8.0])
    expected = np.zeros((3, 3))
    for ik, slope in enumerate(k):
        for xi, ti, wi in zip(x, t, weights):
            x0 = xi - 2 * slope * ti
            for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                if a <= x0 < b:
                    expected[ik, i] += wi
    np.testing.assert_array_equal(
        gfh.original_version_nonuni_fast(x, t, k, edges, weights, 3.0), expected
    )


@pytest.mark.parametrize("f0,epoch", [(105.0, 0.0), (105.03, 60000.0)])
def test_nonuniform_exponential_track_recovery(f0, epoch):
    t = np.arange(-25.0, 26.0)
    k = 0.001
    f = f0 * np.exp(-k * t)
    gridk = np.array([k / 2, k, 2 * k])
    p = np.vstack([epoch + t / 86400, f, np.ones_like(t)])
    job = gfh.make_hm_job_struct(95.0, 110.0, 4.0, 50.0, 1.0, 0.5, gridk, epoch)
    m, info = gfh.LongT_GENERALIZED_fasthough_nonuni(p, job)
    r, c = np.unravel_index(np.argmax(m), m.shape)
    assert r == 1 and m[r, c] == len(t)
    assert abs(info["gridx"][c] - np.log(f0)) <= info["dx"][c]
    assert abs(gfh.get_f0_from_x0(info["gridx"][c], 1.0) - f0) <= 0.25


def test_uniform_exponential_track_recovery():
    t = np.arange(0.0, 51.0)
    f0, k = 105.03, 0.001
    p = np.vstack([t / 86400, f0 * np.exp(-k * t), np.ones_like(t)])
    # Uniform n=1 implementation expects signed logarithmic slope.
    gridk = np.array([-2 * k, -k, -k / 2])
    job = gfh.make_hm_job_struct(95.0, 110.0, 4.0, 50.0, 1.0, 0.0, gridk, 0.0)
    m, info = gfh.LongT_GENERALIZED_fasthough(p, job)
    r, c = np.unravel_index(np.argmax(m), m.shape)
    assert r == 1
    assert m[r, c] == len(t)
    assert abs(info["gridx"][c] - np.log(f0)) <= info["dx"]


def test_legacy_gfh_counts_final_timestamp():
    t = np.arange(5.0)
    p = np.vstack([t / 86400, np.full(5, 104.1), np.ones(5)])
    job = gfh.make_hm_job_struct(
        100.0, 110.0, 4.0, 4.0, 5.0, 0.0, np.array([0.0, 1e-12]), 0.0
    )
    m, _ = gfh.hfdf_hough_transients(p, job)
    assert m.max() == len(t)


def test_gfh_is_import_safe_in_a_fresh_interpreter():
    # The full suite loads physics through other test modules, so verify
    # the public package and GFH conversion in an isolated Python process.
    env = os.environ.copy()
    source_root = str(Path(gfh.__file__).resolve().parents[1])
    env["PYTHONPATH"] = source_root + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    code = """
import pyhough
import numpy as np
assert np.isclose(pyhough.physics.get_f0_from_x0(100.0**(-2), 3), 100.0)
from pyhough import gfh
assert np.isclose(gfh.get_f0_from_x0(np.log(105.0), 1), 105.0)
assert np.isclose(gfh.get_f0_from_x0(100.0**(-8/3), 11/3), 100.0)
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.parametrize("n", [1.0, 5.0, 11 / 3])
def test_nonuniform_public_weights(n):
    t = np.array([-4., -1., 0., 2., 5.])
    k = 0.001 if n == 1 else 0.02 / 105.**n
    gridk = k * np.array([0., 1., 2.])
    f0 = 105.03
    sign = 1 if n == 11 / 3 else -1
    f = (f0 * np.exp(-k * t) if n == 1 else
         (f0**(1 - n) - sign * (n - 1) * k * t)**(1 / (1 - n)))
    powers = np.array([0., 1.25, 2.5, 4., 8.])
    peaks = np.vstack([t / 86400, f, powers])
    job = gfh.make_hm_job_struct(100., 110., 8., 9., n, 0.5, gridk, 0.)
    before = peaks.copy()
    count, _ = gfh.LongT_GENERALIZED_fasthough_nonuni(peaks, job.copy())
    ones, _ = gfh.LongT_GENERALIZED_fasthough_nonuni(
        peaks, job.copy(), weights=np.ones(len(t)))
    weighted, _ = gfh.LongT_GENERALIZED_fasthough_nonuni(
        peaks, job.copy(), weights=peaks[2])
    zero, _ = gfh.LongT_GENERALIZED_fasthough_nonuni(
        peaks, job.copy(), weights=np.zeros(len(t)))

    np.testing.assert_array_equal(count, ones)
    np.testing.assert_array_equal(zero, np.zeros_like(count))
    assert count[1].max() == len(t)
    assert weighted[1].max() == powers.sum()

    # Compare every cell against independent one-point number-count maps.
    expected = np.zeros_like(weighted)
    for i, power in enumerate(powers):
        single, _ = gfh.LongT_GENERALIZED_fasthough_nonuni(
            peaks[:, i:i+1], job.copy())
        expected += power * single
    np.testing.assert_array_equal(weighted, expected)
    np.testing.assert_array_equal(peaks, before)


@pytest.mark.parametrize("weights", [[1.], [[1., 2.]], [1., np.nan], [1., np.inf]])
def test_nonuniform_invalid_weights(weights):
    peaks = np.array([[0., 1. / 86400], [105., 105.], [2., 3.]])
    job = gfh.make_hm_job_struct(
        100., 110., 4., 1., 5., 0., np.array([0., 1e-12]), 0.)
    with pytest.raises(ValueError, match="weights must"):
        gfh.LongT_GENERALIZED_fasthough_nonuni(peaks, job, weights=weights)

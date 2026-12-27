from types import SimpleNamespace

import numpy as np
import pytest
from pyhough import gfh


def reference_stats(freqs, sec, k, n, p0):
    """Small transparent loop: enumerate frequency/time opportunities."""
    x_samples = np.log(freqs) if n == 1 else freqs ** (1 - n)
    edges = np.sort(x_samples)
    mu = np.zeros((len(edges) - 1, len(k)))
    var = np.zeros_like(mu)
    sign = -1 if n in (1, 11 / 3) else 1
    factor = 1 if n == 1 else n - 1
    for ik, ki in enumerate(k):
        for t, p in zip(sec, p0):
            for x in x_samples:
                x0 = x - factor * sign * ki * t
                for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                    if a <= x0 < b:
                        mu[i, ik] += p
                        var[i, ik] += p * (1 - p)
                        break
    return mu, np.sqrt(var)


@pytest.mark.parametrize("n", [1.0, 3.0, 5.0, 7.0, 11 / 3])
@pytest.mark.parametrize("vary", [False, True])
@pytest.mark.parametrize("use_object", [False, True])
def test_numpy_and_numba_match_brute_force(n, vary, use_object):
    freqs = np.arange(100.0, 106.5, 0.5)
    epoch = 60000.0
    t = epoch + np.array([-13.0, -3.0, 9.0, 25.0]) / 86400.0
    sec = (t - epoch) * 86400
    p0 = np.array([0.01, 0.0, 0.2, 1.0]) if vary else np.full(4, 0.17)
    p_arg = p0 if vary else 0.17
    k = np.array([0.01, 0.015, 0.047]) / 103.0**n
    x = np.sort(np.log(freqs) if n == 1 else freqs ** (1 - n))[:-1]
    info = {"tim": t, "freq_band": (freqs[0], freqs[-1])}
    if use_object:
        info = SimpleNamespace(**info)
    ref = reference_stats(freqs, sec, k, n, p0)
    a = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(x, k, n, 2.0, info, epoch, p_arg)
    b = gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        x, k, n - 1, 2.0, info, epoch, p_arg
    )
    for a_i, b_i, r_i in zip(a, b, ref):
        assert a_i.shape == (len(x), len(k))
        np.testing.assert_allclose(a_i, r_i, atol=1e-12)
        np.testing.assert_allclose(b_i, r_i, atol=1e-12)
        assert np.all(a_i >= 0)


@pytest.mark.parametrize(
    "method,parameter",
    [
        (gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids, 3.0),
        (gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids, 2.0),
    ],
)
def test_stats_reject_wrong_probability_array_length(method, parameter):
    x = np.sort(np.arange(100.0, 104.0) ** -2)[:-1]
    with pytest.raises(ValueError, match="length Nt"):
        method(
            x,
            np.array([0.0, 1e-9]),
            parameter,
            1.0,
            {"tim": np.arange(5.0) / 86400, "freq_band": [100.0, 103.0]},
            0.0,
            [0.1, 0.2],
        )


def test_noise_only_critical_ratio_at_a_single_bin():
    # Independent Bernoulli selections; tests mean/variance not a claim
    # that real overlapping SFTs satisfy this noise model.
    rng = np.random.default_rng(1187)
    t = np.arange(30.0) / 86400
    p0 = np.linspace(0.05, 0.25, len(t))
    f = np.arange(100.0, 104.0)
    x = np.sort(f**-2)[:-1]
    mu, st = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        x, np.array([0.0]), 3.0, 1.0, {"tim": t, "freq_band": [100.0, 103.0]}, 0.0, p0
    )
    # One interior frequency per bin at k=0.
    np.testing.assert_allclose(mu, p0.sum())
    np.testing.assert_allclose(st, np.sqrt(np.sum(p0 * (1 - p0))))
    draws = (rng.random((10000, len(p0))) < p0).sum(axis=1)
    cr = (draws - mu[1, 0]) / st[1, 0]
    assert cr.mean() == pytest.approx(0.0, abs=0.05)
    assert cr.std() == pytest.approx(1.0, abs=0.05)


# Floating-point edge placement matters even at zero slope. These
# parameterizations isolate the issue from all reference-time arithmetic.
@pytest.mark.parametrize("n", [1.0, 3.0, 5.0, 7.0, 11 / 3])
def test_fast_stats_zero_slope_one_opportunity_per_bin(n):
    f = np.arange(100.0, 106.5, 0.5)
    x = np.sort(np.log(f) if n == 1 else f ** (1 - n))[:-1]
    p = np.array([0.1, 0.2, 0.0, 0.7])
    args = (
        x,
        np.array([0.0]),
        n - 1,
        2.0,
        {"tim": np.arange(4.0) / 86400, "freq_band": (100.0, 106.0)},
        0.0,
        p,
    )
    mu, st = gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids(*args)
    np.testing.assert_allclose(mu, p.sum(), atol=1e-12)
    np.testing.assert_allclose(st, np.sqrt(np.sum(p * (1 - p))), atol=1e-12)


@pytest.mark.parametrize("n", [1.0, 5.0, 7.0, 11 / 3])
def test_numpy_stats_zero_slope_one_opportunity_per_bin(n):
    f = np.arange(100.0, 106.5, 0.5)
    x = np.sort(np.log(f) if n == 1 else f ** (1 - n))[:-1]
    p = np.array([0.1, 0.2, 0.0, 0.7])
    mu, st = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        x,
        np.array([0.0]),
        n,
        2.0,
        {"tim": np.arange(4.0) / 86400, "freq_band": (100.0, 106.0)},
        0.0,
        p,
    )
    np.testing.assert_allclose(mu, p.sum(), atol=1e-12)
    np.testing.assert_allclose(st, np.sqrt(np.sum(p * (1 - p))), atol=1e-12)


@pytest.mark.parametrize("n", [1.0, 5.0, 7.0, 11 / 3])
def test_nonuniform_map_agrees_with_fast_stats_on_complete_peakmap(n):
    # p0=1: expected mean equals the actual count map if every
    # frequency-time opportunity is present. This is independent of the
    # approximation that peaks are Bernoulli-distributed.
    f = np.arange(100.0, 106.5, 0.5)
    t = np.array([0.0, 1.0, 2.0])
    p = np.vstack(
        [np.repeat(t / 86400, len(f)), np.tile(f, len(t)), np.ones(len(t) * len(f))]
    )
    k = np.array([0.0])
    job = gfh.make_hm_job_struct(100.0, 106.0, 2.0, 2.0, n, 0.0, k, 0.0)
    counts, info = gfh.LongT_GENERALIZED_fasthough_nonuni(p, job)
    mu, st = gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        info["gridx"],
        k,
        n - 1,
        2.0,
        {"tim": t / 86400, "freq_band": [100.0, 106.0]},
        0.0,
        1.0,
    )
    np.testing.assert_allclose(st, 0.0)
    np.testing.assert_allclose(counts, mu.T)


@pytest.mark.parametrize("n", [1.0, 3.0, 11 / 3])
def test_stats_match_actual_frequency_bins_with_gaps(n):
    # Non-grid-aligned search boundaries, actual FFT centers, and a vetoed SFT.
    # p0=1 for a valid SFT with all opportunities present; p0=0 for a gap.
    tfft = 5.0
    fmin, fmax = 100.1, 106.37
    f = np.arange(502, 532, dtype=float) / tfft
    times = 60000.0 + np.array([-10.0, 0.0, 10.0, 20.0]) / 86400
    live = np.array([True, False, True, True])
    k = np.array([0.0, 0.01, 0.04]) / 103.0**n
    peaks = np.vstack([np.repeat(times[live], len(f)),
                       np.tile(f, np.count_nonzero(live)),
                       np.ones(len(f) * np.count_nonzero(live))])
    job = gfh.make_hm_job_struct(fmin, fmax, tfft, 30.0, n, 0.0, k, 60000.0)
    counts, job = gfh.LongT_GENERALIZED_fasthough_nonuni(peaks, job)
    info = {"tim": times, "freq_band": (fmin, fmax), "freqs": f}
    for method, param in [
        (gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n),
        (gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n - 1),
    ]:
        mu, st = method(job["gridx"], k, param, tfft, info, 60000.0, live.astype(float))
        np.testing.assert_array_equal(mu.T, counts)
        np.testing.assert_array_equal(st, 0.0)

def test_pbh_reference_epoch_one_opportunity_per_bin():
    # The real O4a comparison had an SFT exactly at the GFH epoch.
    # Every bin must get one opportunity even for nonzero chirp slopes.
    f = np.arange(71., 170., 2.)
    n = 11 / 3
    epoch = 60088.72053240741
    k = np.geomspace(7e-9, 1.2e-8, 14)
    x = np.sort(f ** (1 - n))[:-1]
    info = {"tim": np.array([epoch]), "freq_band": [71., 169.], "freqs": f}
    args = (0.5, info, epoch, np.array([0.28]))
    for func, exponent in [
        (gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n),
        (gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n - 1),
    ]:
        mu, st = func(x, k, exponent, *args)
        np.testing.assert_allclose(mu, 0.28, rtol=0, atol=1e-15)
        np.testing.assert_allclose(st**2, 0.28 * 0.72, rtol=0, atol=1e-15)

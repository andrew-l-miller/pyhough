"""Full spectrogram GFH: geometry and ideal-noise statistic regression."""
import numpy as np
import pytest
from scipy.stats import chi2, ncx2
from pyhough import gfh


@pytest.mark.parametrize("n", [1., 3., 5., 7., 11/3])
def test_full_power_matches_sparse_accumulator(n):
    freqs = np.arange(98., 112.5, 0.5)
    epoch = 60000.
    t = epoch + np.array([-30., -7., 0., 8., 36.]) / 86400
    k = (0.03 / 105.**n) * np.array([2., 0., 1., 8.])
    job = gfh.make_hm_job_struct(100., 110., 2., 66., n, 0.5, k, epoch)
    power = np.random.default_rng(218).exponential(size=(len(freqs), len(t)))
    power[2, 0] = np.nan
    power[:, 3] = np.nan
    power[5, 1] = 0.
    before = power.copy()
    P, N, CR, info = gfh.full_power_gfh(t, freqs, power, job.copy())

    # Independent flattened reference using the existing sparse GFH kernel.
    flat_power = power.T.ravel()
    good = np.isfinite(flat_power)
    flat_freqs = np.tile(freqs, len(t))[good]
    flat_t = np.repeat((t-epoch)*86400., len(freqs))[good]
    factor = 1. if n == 1 else n-1
    x = np.log(flat_freqs) if n == 1 else flat_freqs ** (-factor)
    gridf = np.arange(100., 110.5, 0.5)
    edges = np.log(gridf) if n == 1 else np.flip(gridf**(-factor))
    signed_k = k if n in (3, 5, 7) else -k
    ref_P = gfh.original_version_nonuni_fast(
        x, flat_t, signed_k, edges, flat_power[good], n)
    ref_N = gfh.original_version_nonuni_fast(
        x, flat_t, signed_k, edges, np.ones(x.size), n)

    np.testing.assert_allclose(P, ref_P, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(N, ref_N)
    np.testing.assert_array_equal(info['gridx'], edges[:-1])
    np.testing.assert_allclose(CR[N>0], (ref_P[N>0]-ref_N[N>0])/np.sqrt(ref_N[N>0]))
    assert np.all(np.isnan(CR[N==0]))
    np.testing.assert_array_equal(power, before)
    assert info['which_hough'] == 'gfh_nonuni'
    assert info['statistic'] == 'power_sum'


def test_zero_power_is_valid_and_missing_sft_is_not():
    t = np.array([0., 1./86400, 2./86400])
    f = np.array([100., 101., 102.])
    job = gfh.make_hm_job_struct(100., 102., 1., 2., 1., 0., np.array([0.]), 0.)
    power = np.array([[0., np.nan, np.nan], [3., np.nan, 1.], [9., np.nan, 9.]])
    P, N, CR, _ = gfh.full_power_gfh(t, f, power, job)
    np.testing.assert_array_equal(P, [[0., 4.]])
    np.testing.assert_array_equal(N, [[1, 2]])
    np.testing.assert_allclose(CR, [[-1., np.sqrt(2.)]])


def test_empty_and_all_masked_inputs():
    f = np.array([100., 101., 102.])
    job = gfh.make_hm_job_struct(100., 102., 1., 2., 1., 0., np.array([0.]), 0.)
    for t, power in [(np.array([]), np.empty((3, 0))),
                     (np.array([0.]), np.full((3, 1), np.nan))]:
        P, N, CR, _ = gfh.full_power_gfh(t, f, power, job.copy())
        np.testing.assert_array_equal(P, [[0., 0.]])
        np.testing.assert_array_equal(N, [[0, 0]])
        assert np.isnan(CR).all()


@pytest.mark.parametrize("power", [np.ones((2, 3)), np.full((3, 2), -1.),
                                  np.full((3, 2), np.inf), np.ones((3, 2))*1j])
def test_invalid_power(power):
    t = np.array([0., 1./86400])
    f = np.array([100., 101., 102.])
    job = gfh.make_hm_job_struct(100., 102., 1., 2., 1., 0., np.array([0.]), 0.)
    with pytest.raises(ValueError, match="normalized_power"):
        gfh.full_power_gfh(t, f, power, job)


@pytest.mark.parametrize("lam", [0., 0.8])
def test_ideal_noise_and_signal_distribution(lam):
    # Thousands of independent, bin-aligned templates at k=0.
    rng = np.random.default_rng(9217)
    nt, nf = 16, 4097
    t = np.arange(nt)/86400.
    f = np.arange(nf, dtype=float) + 100.
    job = gfh.make_hm_job_struct(f[0], f[-1], 1., nt-1, 1., 0., np.array([0.]), 0.)
    z = rng.standard_normal((nf, nt)) + np.sqrt(lam)
    y = rng.standard_normal((nf, nt))
    powers = (z*z + y*y)/2.
    P, N, CR, _ = gfh.full_power_gfh(t, f, powers, job)
    assert np.all(N == nt)
    assert abs(P.mean() - nt*(1+lam/2)) < 0.2
    assert abs(P.var() - nt*(1+lam)) < 2.
    # Compare the observed 95th percentile to the theoretical tail.
    threshold = (chi2.isf(.05, 2*nt) if lam == 0
                 else ncx2.isf(.05, 2*nt, nt*lam))/2
    assert abs(np.mean(P > threshold) - .05) < .015
    assert abs(CR.mean() - np.sqrt(nt)*lam/2) < .05


@pytest.mark.parametrize("npix", [1, 4, 30, 512])
def test_full_power_significance_exact_normal(npix):
    from scipy.stats import gamma, norm
    q = np.array([1e-8, .01, .25, .5, .9, 1-1e-8])
    P = gamma.ppf(q, a=npix)
    counts = np.full(q.shape, npix)
    p, z = gfh.full_power_significance(P, counts)
    np.testing.assert_allclose(p, 1-q, rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(z, norm.ppf(q), rtol=1e-8, atol=1e-10)


def test_significance_extreme_tails_and_empty_bins():
    # Gamma(1,1) is exponential. Verify stable inversion even when
    # direct subtraction from a probability of one would round to zero.
    P = np.array([0., 1e-25, 80., 0., np.nan])
    N = np.array([1, 1, 1, 0, 0])
    p, z = gfh.full_power_significance(P, N)
    assert p[0] == 1 and np.isneginf(z[0])
    assert np.isfinite(z[1]) and z[1] < -9
    assert np.isfinite(z[2]) and z[2] > 10
    np.testing.assert_allclose(p[2], np.exp(-80))
    assert np.isnan(p[3:]).all() and np.isnan(z[3:]).all()


@pytest.mark.parametrize("P,N", [([1.], [1,2]), ([1.], [-1]),
                                  ([1.], [1.5]), ([-1.], [1]),
                                  ([np.nan], [1]), ([1.], [np.nan])])
def test_significance_rejects_invalid_inputs(P, N):
    with pytest.raises(ValueError):
        gfh.full_power_significance(P, N)

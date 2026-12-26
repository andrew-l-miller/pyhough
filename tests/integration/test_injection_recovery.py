"""Small synthetic end-to-end tests, without real SFDB data or ephemerides."""

import numpy as np
import pytest

from pyhough import gfh, hm, inject, pm, physics, cand_sel
from pyhough import provider_injections as providers
from pyhough import signal_simulations as sim


def make_spectrogram(provider, starts, tfft, sample_rate, band, seed=417):
    """Inject into independent complex SFTs with known unit noise power.

    Use actual waveform/injection APIs and keep the peakmap's frequency x
    time convention. This is an analytic complex SFT convention, not an
    assertion about real-data detector strain normalization.
    """
    rng = np.random.default_rng(seed)
    N = int(tfft * sample_rate)
    f = np.arange(N) / tfft
    cut = (f >= band[0]) & (f <= band[1])
    cols = []
    for i, t0 in enumerate(starts):
        tt = t0 + np.arange(N) / sample_rate
        a, fi = provider(tt, i)
        sft = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
        sft = inject.inject_into_sft(tt, fi, a, sft, 1.0)
        cols.append(np.abs(sft[cut]) ** 2)
    return f[cut], np.column_stack(cols)


def context(vs=None):
    return providers.InjContext(
        inject.Source(0.0, 0.0, 0.0, 0.0), np.ones(1), np.zeros(1), vs
    )


@pytest.mark.parametrize("fdot", [0.0, -0.125])
def test_monochromatic_and_linear_drift_recovery(fdot):
    starts = np.arange(12.0) * 4
    tfft = 2.0
    rate = 256.0
    f0 = 105.0
    p = providers.Injection(
        providers.provider_sinusoid_drift(f0, fdot, 0.25), context()
    )
    f, spec = make_spectrogram(p, starts, tfft, rate, (96.0, 110.0))
    # Strong signal: each SFT's loudest bin tracks the injected midpoint.
    np.testing.assert_allclose(
        f[np.argmax(spec, axis=0)], f0 + fdot * (starts + tfft / 2), atol=1 / tfft
    )
    pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=3)
    k = np.array([-0.25, -0.125, 0.0, 0.125, 0.25])
    hmap = hm.hfdf_hough(pt, pf, tfft, k, 0.0)
    row, col = np.unravel_index(np.argmax(hmap), hmap.shape)
    assert k[row] == fdot
    assert abs(pf.min() + col / tfft - f0) <= 1 / tfft
    assert hmap[row, col] >= len(starts) - 2


def test_doppler_modulated_cw_peakmap_recovery():
    tfft = 32.0
    starts = np.arange(10) * tfft
    f0 = 400.0
    # Vary projected speeds by one Fourier bin per sign.
    vx = np.resize(np.array([-1.0, 0.0, 1.0]), len(starts)) / (tfft * f0)
    v = np.column_stack((vx, np.zeros_like(vx), np.zeros_like(vx)))
    p = providers.Injection(providers.provider_cw(f0, 0.0, 0.0, 0.0, 0.05), context(v))
    f, spec = make_spectrogram(p, starts, tfft, 512.0, (399.5, 400.5))
    # Use strong signal peaks only to check correction independently of noise peaks.
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=100)
    assert len(pf) == len(starts)
    assert np.ptp(pf) > 0.0
    corrected = pm.remove_doppler_from_peakmap(
        pt, pf, index, np.array([1.0, 0.0, 0.0]), v.T, len(starts)
    )
    np.testing.assert_allclose(corrected, f0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("n", [3.0, 5.0, 7.0, 11 / 3])
@pytest.mark.parametrize(
    "method", [gfh.LongT_GENERALIZED_fasthough, gfh.LongT_GENERALIZED_fasthough_nonuni]
)
def test_power_law_injection_recovery(n, method):
    # Time evolution is significant over the observation but small within each SFT.
    # Grids bracket the true k and x0 independently of recovered values.
    tfft = 4.0
    starts = np.arange(24) * tfft
    f0 = 104.3
    k = 0.025 / f0**n
    sign = 1 if n == 11 / 3 else -1
    p = providers.Injection(providers.provider_power_law(f0, n, 0.25, k=k), context())
    f, spec = make_spectrogram(p, starts, tfft, 256.0, (100.0, 110.0))
    tmid = starts + tfft / 2
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(tmid, f, spec, threshold=100)
    # Leakage may create additional peaks; require a near-track peak in every SFT.
    truth = (f0 ** (1 - n) - sign * (n - 1) * k * tmid) ** (1 / (1 - n))
    for i, fi in enumerate(truth):
        assert np.any(abs(pf[index[i] : index[i + 1]] - fi) <= 1 / tfft)
    gridk = k * np.array([0.1, 0.5, 1.0, 1.5, 2.0])
    epoch = 60000.0 + (tmid[0] + tmid[-1]) / 2 / 86400.0
    job = gfh.make_hm_job_struct(
        100.0, 110.0, tfft, starts[-1] + tfft, n, 0.5, gridk, epoch
    )
    hmap, info = method(np.vstack([60000 + pt / 86400, pf, pp]), job)
    # True k row should retain most counts across at most a few x bins.
    expected = (f0 ** (1 - n) - sign * (n - 1) * k * tmid.mean()) ** (1 / (1 - n))
    # Quantizing f into SFT bins spreads counts into adjacent x bins.
    # Require that the physical reference-frequency neighbourhood at
    # the exact k contains nearly all signal counts, not that all counts
    # fall in a single transformed bin.
    freq_grid = physics.get_f0_from_x0(info["gridx"], n)
    near = abs(freq_grid - expected) <= 2 / tfft
    assert hmap[2, near].sum() >= 0.9 * len(starts)
    r, c = np.unravel_index(np.argmax(hmap), hmap.shape)
    assert abs(gridk[r] / k - 1) <= 0.5
    recovered = physics.get_f0_from_x0(info["gridx"][c], n)
    assert abs(recovered - expected) <= 2 / tfft


@pytest.mark.parametrize("selector", [
    cand_sel.select_cands_transients_nonuni, cand_sel.select_cands_global
])
def test_binary_chirp_recovery_with_cr_and_coincidence(selector):
    # Physical (solar-mass) parameterization; middle reference epoch.
    mc, n, f0 = 0.03, 11 / 3, 100.6
    k = physics.calc_k(mc)
    tfft = 2.0
    starts = np.arange(40) * tfft
    tmid = starts + tfft / 2
    p = providers.Injection(providers.provider_power_law(f0, n, 0.3, mc=mc), context())
    f, spec = make_spectrogram(p, starts, tfft, 256.0, (99.0, 110.0))
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(tmid, f, spec, threshold=3.0)
    epoch = 60000.0 + tmid.mean() / 86400
    times = 60000.0 + tmid / 86400
    gridk = k * np.array([0.4, 0.7, 1.0, 1.3, 1.6])
    job = gfh.make_hm_job_struct(
        99.0, 110.0, tfft, starts[-1] + tfft, n, 0.5, gridk, epoch
    )
    hmap, info = gfh.LongT_GENERALIZED_fasthough_nonuni(
        np.vstack([60000 + pt / 86400, pf, pp]), job
    )
    p0 = pm.calc_p0_empirical(np.ones(len(pf)), index, len(f))
    mu, st = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        info["gridx"],
        gridk,
        n,
        tfft,
        {"tim": times, "freq_band": (99.0, 110.0)},
        epoch,
        p0,
    )
    cr = np.divide(hmap - mu.T, st.T, out=np.zeros_like(hmap), where=st.T > 0)
    info.update(MU=mu, ST=st)
    # Both selectors return the physical positive chirp-k.
    cand, details = selector(cr, info, 5)
    cand = cand[:, np.any(cand != 0, axis=0)]
    assert details["ncand"] > 0
    xref = f0 ** (1 - n) - (n - 1) * k * tmid.mean()
    found, best, dist, _, _ = cand_sel.coin_inj_cand(cand, xref, k, coin_dist=3.0)
    assert found
    assert best[5] > 4.0
    assert dist <= 3.0
    assert abs(physics.calc_mc_with_k(best[3]) / mc - 1) < 0.25


@pytest.mark.parametrize("order", [1, 1.5, 2, 2.5, 3, 3.5])
def test_pn_chirp_recovery_with_quasinewtonian_templates(order):
    # Noise-free frequency-track-level recovery. This is a small smoke
    # regression, not a calibrated claim about the full search parameter space.
    n = 11 / 3
    m1 = m2 = 0.03 * 2**0.2
    mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    k = physics.calc_k(mc)
    tc = physics.calc_time_to_coalescence(mc, 101.0)
    t = np.arange(0.0, 81.0, 1.0)
    a, f = sim.simulate_cbc_pn(t, m1, m2, tc, 1.0, order)
    epoch = 60000.0 + t.mean() / 86400.0
    job = gfh.make_hm_job_struct(
        99.0, 110.0, 2.0, 80.0, n, 0.5, k * np.linspace(0.8, 1.2, 41), epoch
    )
    m, info = gfh.LongT_GENERALIZED_fasthough_nonuni(
        np.vstack([60000 + t / 86400, f, a]), job
    )
    r, c = np.unravel_index(np.argmax(m), m.shape)
    mc_rec = physics.calc_mc_with_k(info["gridk"][r])
    expected_f = sim.cbc_calc_pn_freq(m1, m2, tc - t.mean(), order)[0]
    assert m[r, c] >= 0.9 * len(t)
    assert abs(mc_rec / mc - 1) < 0.1
    assert abs(physics.get_f0_from_x0(info["gridx"][c], n) - expected_f) <= 0.5


def test_seeded_noise_peakmap_gfh_background():
    # An interior frequency bin at k=0 has one opportunity per independent
    # SFT, and avoids the problematic exact-edge cases for n!=3.
    rng = np.random.default_rng(9623)
    tfft = 2.0
    freqs = np.arange(100.0, 106.5, 0.5)
    times = np.arange(48) * tfft
    epoch = 60000.0
    threshold = 2.5
    q = np.exp(-threshold)
    p0 = q - q * q + q**3 / 3
    job = gfh.make_hm_job_struct(
        100.0, 106.0, tfft, times[-1], 3.0, 0.0, np.array([0.0]), epoch
    )
    counts = []
    target = 103.0
    for _ in range(250):
        spec = rng.exponential(size=(len(freqs), len(times)))
        pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(times, freqs, spec, threshold)
        m, info = gfh.LongT_GENERALIZED_fasthough_nonuni(
            np.vstack([epoch + pt / 86400, pf, pp]), job
        )
        i = np.argmin(abs(info["gridx"] - target**-2))
        counts.append(m[0, i])
    mu, st = gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        info["gridx"],
        np.array([0.0]),
        2.0,
        tfft,
        {"tim": epoch + times / 86400, "freq_band": [100.0, 106.0]},
        epoch,
        p0,
    )
    cr = (np.array(counts) - mu[i, 0]) / st[i, 0]
    assert abs(cr.mean()) < 0.25
    assert cr.std() == pytest.approx(1.0, abs=0.20)


def test_peak_selection_efficiency_increases_with_injected_amplitude():
    # Common random numbers isolate amplitude response from noise draws.
    # This measures peak efficiency in a single bin rather than search VT.
    starts = np.arange(256.0)
    rates = []
    for amplitude in [0.0, 0.5 / 64, 2.0 / 64, 5.0 / 64]:
        p = providers.Injection(providers.provider_sinusoid(12.0, amplitude), context())
        f, spec = make_spectrogram(p, starts, 1.0, 64.0, (10.0, 14.0), seed=218)
        pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=3.0)
        rates.append(np.count_nonzero(pf == 12.0) / len(starts))
    assert rates[0] < 0.12
    assert rates[2] > rates[0] + 0.35
    assert rates[3] > 0.95
    assert np.all(np.diff(rates) > 0)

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


def sft_description(amplitude, starts, tfft, rate, band, threshold, seed=417):
    return (
        f"A0={amplitude:.6g} (synthetic waveform units; not calibrated strain), "
        f"noise E[|SFT|^2]=1, Re/Im sigma=1/sqrt(2), seed={seed}; "
        f"{len(starts)} SFTs, TFFT={tfft:g} s, df={1/tfft:g} Hz, "
        f"sample rate={rate:g} Hz, band={band[0]:g}-{band[1]:g} Hz, "
        f"peak threshold={threshold:g}"
    )


def report_power_law_cr(report, method, info, hmap, f, tmid, pf,
                        k, expected, r, c):
    """Report-only pooled empirical CR using the actual Hough binning.

    The complete peakmap enumerates every frequency-time opportunity;
    the pooled peak fraction includes signal peaks and is not a
    calibrated noise-only false-alarm model. Both grid types use their
    own transform, rather than applying nonuniform statistics to a
    uniform map.
    """
    times = 60000 + tmid / 86400
    full = np.vstack([np.repeat(times, len(f)),
                      np.tile(f, len(times)),
                      np.ones(len(f) * len(times))])
    opportunities, full_info = method(full, dict(info))
    if opportunities.shape != hmap.shape or not np.array_equal(
        full_info["gridx"], info["gridx"]
    ):
        report("CR and coincidence unavailable: opportunity map grid differs.")
        return
    p0 = len(pf) / (len(f) * len(tmid))
    mu = opportunities * p0
    st = np.sqrt(opportunities * p0 * (1 - p0))
    cri = np.divide(hmap - mu, st, out=np.full(hmap.shape, -np.inf),
                    where=st > 0)
    report(
        f"Pooled empirical p0={p0:.6g} (includes injected peaks); "
        f"loudest count pixel: mu={mu[r,c]:.4g}, sigma={st[r,c]:.4g}, "
        f"CR={cri[r,c]:.4g}",
    )
    if not np.any(np.isfinite(cri)):
        report("Candidate coincidence: unavailable (zero background variance).")
        return
    job = dict(info, MU=mu.T, ST=st.T)
    cand, details = cand_sel.select_cands_global(cri, job, 5)
    if details["ncand"] == 0:
        report("Candidate coincidence: no finite candidates.")
        return
    n = float(info["n"])
    xref = float(physics.get_x0_from_f0(expected, n))
    found, best, dist, _, contributions = cand_sel.coin_inj_cand(
        cand, xref, k, coin_dist=3.0
    )
    report(
        f"Report-only global CR candidate search: {details['ncand']} candidates; "
        f"coincidence={bool(found)}, distance={dist:.4g} bins (limit 3), "
        f"x-error={contributions[0]:.4g} bins, k-error={contributions[1]:.4g} bins",
        f"Matched candidate: f_ref={best[13]:.8g} Hz, k={best[3]:.8g}, "
        f"CR={best[5]:.4g}",
    )


@pytest.mark.parametrize("fdot", [0.0, -0.125])
def test_monochromatic_and_linear_drift_recovery(fdot, scientific_report):
    starts = np.arange(12.0) * 4
    tfft = 2.0
    rate = 256.0
    f0 = 105.0
    amplitude, band, threshold = 0.25, (96.0, 110.0), 3
    p = providers.Injection(
        providers.provider_sinusoid_drift(f0, fdot, amplitude), context()
    )
    f, spec = make_spectrogram(p, starts, tfft, rate, band)
    # Strong signal: each SFT's loudest bin tracks the injected midpoint.
    np.testing.assert_allclose(
        f[np.argmax(spec, axis=0)], f0 + fdot * (starts + tfft / 2), atol=1 / tfft
    )
    pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=threshold)
    k = np.array([-0.25, -0.125, 0.0, 0.125, 0.25])
    hmap = hm.hfdf_hough_fast(pt, pf, tfft, k, 0.0)
    row, col = np.unravel_index(np.argmax(hmap), hmap.shape)
    recovered = pf.min() + col / tfft
    if scientific_report:
        scientific_report(
            f"Injecting linear CW: f0={f0:g} Hz, fdot={fdot:g} Hz/s.",
            sft_description(amplitude, starts, tfft, rate, band, threshold),
            f"Frequency-Hough recovered f0={recovered:g} Hz, "
            f"fdot={k[row]:g} Hz/s, f-error={recovered-f0:+.4g} Hz "
            f"({(recovered-f0)*tfft:+.4g} Fourier bins), count={hmap[row,col]:g}; "
            f"expected count >= {len(starts)-2}.",
            "CR and candidate coincidence: not calculated in this test.",
        )
    assert k[row] == fdot
    assert abs(recovered - f0) <= 1 / tfft
    assert hmap[row, col] >= len(starts) - 2


def test_doppler_modulated_cw_peakmap_recovery(scientific_report):
    tfft = 32.0
    starts = np.arange(10) * tfft
    f0 = 400.0
    # Vary projected speeds by one Fourier bin per sign.
    vx = np.resize(np.array([-1.0, 0.0, 1.0]), len(starts)) / (tfft * f0)
    v = np.column_stack((vx, np.zeros_like(vx), np.zeros_like(vx)))
    amplitude, rate, band, threshold = 0.05, 512.0, (399.5, 400.5), 100
    p = providers.Injection(providers.provider_cw(f0, 0.0, 0.0, 0.0, amplitude), context(v))
    f, spec = make_spectrogram(p, starts, tfft, rate, band)
    # Use strong signal peaks only to check correction independently of noise peaks.
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=threshold)
    assert len(pf) == len(starts)
    assert np.ptp(pf) > 0.0
    corrected = pm.remove_doppler_from_peakmap(
        pt, pf, index, np.array([1.0, 0.0, 0.0]), v.T, len(starts)
    )
    if scientific_report:
        corrected_array = np.asarray(corrected)
        scientific_report(
            f"Injecting Doppler-modulated CW at intrinsic f0={f0:g} Hz.",
            sft_description(amplitude, starts, tfft, rate, band, threshold),
            f"Uncorrected peaks span {pf.min():.8g}-{pf.max():.8g} Hz; "
            f"corrected range {corrected_array.min():.8g}-{corrected_array.max():.8g} Hz; "
            f"max residual={np.max(abs(corrected_array-f0)):.4g} Hz. "
            f"Recovered {len(pf)} peaks from {len(starts)} SFTs.",
            "Peakmap Doppler correction only; no Hough CR or coincidence.",
        )
    np.testing.assert_allclose(corrected, f0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("n", [3.0, 5.0, 7.0, 11 / 3])
@pytest.mark.parametrize(
    "method", [gfh.LongT_GENERALIZED_fasthough, gfh.LongT_GENERALIZED_fasthough_nonuni]
)
def test_power_law_injection_recovery(n, method, scientific_report):
    # Time evolution is significant over the observation but small within each SFT.
    # Grids bracket the true k and x0 independently of recovered values.
    tfft = 4.0
    starts = np.arange(24) * tfft
    f0 = 104.3
    k = 0.025 / f0**n
    sign = 1 if n == 11 / 3 else -1
    amplitude, rate, band, threshold = 0.25, 256.0, (100.0, 110.0), 100
    p = providers.Injection(providers.provider_power_law(f0, n, amplitude, k=k), context())
    f, spec = make_spectrogram(p, starts, tfft, rate, band)
    tmid = starts + tfft / 2
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(tmid, f, spec, threshold=threshold)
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
    if scientific_report:
        scientific_report(
            f"Injecting power-law n={n:.8g}: f_start={f0:g} Hz, k={k:.8g}, "
            f"fdot_start={sign*k*f0**n:g} Hz/s.",
            sft_description(amplitude, starts, tfft, rate, band, threshold),
            f"Searching with {method.__name__}; reference time={tmid.mean():g} s; "
            f"expected f_ref={expected:.8g} Hz.",
            f"Loudest count pixel: f_ref={float(recovered):.8g} Hz, "
            f"k={gridk[r]:.8g}, f-error={float(recovered-expected):+.4g} Hz "
            f"({float(recovered-expected)*tfft:+.4g} Fourier bins), "
            f"k-error={100*(gridk[r]/k-1):+.4g}%, count={hmap[r,c]:g}.",
            f"True-k row, nearby bins: sum={hmap[2,near].sum():g}; "
            f"required >= {0.9*len(starts):g}.",
        )
        report_power_law_cr(scientific_report, method, info, hmap, f, tmid,
                            pf, k, expected, r, c)
    assert abs(recovered - expected) <= 2 / tfft


@pytest.mark.parametrize("selector", [
    cand_sel.select_cands_transients_nonuni, cand_sel.select_cands_global
])
def test_binary_chirp_recovery_with_cr_and_coincidence(selector, scientific_report):
    # Physical (solar-mass) parameterization; middle reference epoch.
    mc, n, f0 = 0.03, 11 / 3, 100.6
    k = physics.calc_k(mc)
    tfft = 2.0
    starts = np.arange(40) * tfft
    tmid = starts + tfft / 2
    amplitude, rate, band, threshold = 0.3, 256.0, (99.0, 110.0), 3.0
    p = providers.Injection(providers.provider_power_law(f0, n, amplitude, mc=mc), context())
    f, spec = make_spectrogram(p, starts, tfft, rate, band)
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(tmid, f, spec, threshold=threshold)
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
    found, best, dist, _, contributions = cand_sel.coin_inj_cand(cand, xref, k, coin_dist=3.0)
    if scientific_report:
        mc_rec = float(physics.calc_mc_with_k(best[3]))
        f_expected = float(physics.get_f0_from_x0(xref, n))
        f_rec = float(best[13])
        tau_expected = float(physics.calc_time_to_coalescence(mc, f_expected))
        tau_rec = float(physics.calc_time_to_coalescence(mc_rec, f_rec))
        ix = np.argmin(abs(info["gridx"] - best[0]))
        ik = np.argmin(abs(gridk - best[3]))
        scientific_report(
            f"Injecting Newtonian binary n=11/3: Mc={mc:g} Msun, "
            f"f_start={f0:g} Hz, k={float(k):.8g}.",
            sft_description(amplitude, starts, tfft, rate, band, threshold),
            f"Nonuniform GFH + {selector.__name__}; reference time={tmid.mean():g} s.",
            f"Expected/recovered f_ref={f_expected:.8g}/{f_rec:.8g} Hz "
            f"({(f_rec-f_expected)*tfft:+.4g} Fourier bins); "
            f"Mc_rec={mc_rec:.8g} Msun ({100*(mc_rec/mc-1):+.4g}%), "
            f"k_rec={best[3]:.8g}.",
            f"Expected/recovered tau_c at reference epoch="
            f"{tau_expected:.8g}/{tau_rec:.8g} s "
            f"(error={tau_rec-tau_expected:+.4g} s).",
            f"Number count={hmap[ik,ix]:g}; empirical p0 mean={np.mean(p0):.6g}, "
            f"mu={mu[ix,ik]:.4g}, sigma={st[ix,ik]:.4g}; "
            f"CR={best[5]:.4g} (required >4).",
            f"Candidates={details['ncand']}; coincidence={bool(found)}, "
            f"distance={dist:.4g} bins (limit 3); "
            f"x-error={contributions[0]:.4g} bins, k-error={contributions[1]:.4g} bins.",
        )
    assert found
    assert best[5] > 4.0
    assert dist <= 3.0
    assert abs(physics.calc_mc_with_k(best[3]) / mc - 1) < 0.25


@pytest.mark.parametrize("order", [1, 1.5, 2, 2.5, 3, 3.5])
def test_pn_chirp_recovery_with_quasinewtonian_templates(order, scientific_report):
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
    if scientific_report:
        f_rec = float(physics.get_f0_from_x0(info["gridx"][c], n))
        scientific_report(
            f"{order:g}PN frequency-track test: m1=m2={m1:.8g} Msun, "
            f"Mc={mc:.8g} Msun, {len(t)} exact samples, span={t[-1]-t[0]:g} s.",
            "Noise-free exact frequency track (no strain/SFT injection); "
            "recovered with quasi-Newtonian nonuniform GFH templates.",
            f"Mc_rec={float(mc_rec):.8g} Msun "
            f"({100*(float(mc_rec)/mc-1):+.4g}%), "
            f"expected f_ref={float(expected_f):.8g} Hz, "
            f"f_ref_rec={f_rec:.8g} Hz, f-error={f_rec-float(expected_f):+.4g} Hz, "
            f"count={m[r,c]:g}/{len(t)}.",
            "No CR or candidate coincidence calculated for this noise-free test.",
        )
    assert m[r, c] >= 0.9 * len(t)
    assert abs(mc_rec / mc - 1) < 0.1
    assert abs(physics.get_f0_from_x0(info["gridx"][c], n) - expected_f) <= 0.5


def test_seeded_noise_peakmap_gfh_background(scientific_report):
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
    if scientific_report:
        scientific_report(
            f"Noise only: 250 realizations, independent exponential power (mean=1), "
            f"{len(times)} SFTs per realization, n=3, k=0, TFFT={tfft:g} s, "
            f"threshold={threshold:g}, seed=9623.",
            f"At {target:g} Hz: theoretical p0={p0:.6g}, "
            f"mu={mu[i,0]:.4g}, sigma={st[i,0]:.4g}; "
            f"measured count mean={np.mean(counts):.4g}, std={np.std(counts):.4g}.",
            f"CR mean={cr.mean():+.4g} (expected 0, tolerance 0.25), "
            f"std={cr.std():.4g} (expected 1, tolerance 0.20).",
        )
    assert abs(cr.mean()) < 0.25
    assert cr.std() == pytest.approx(1.0, abs=0.20)


def test_peak_selection_efficiency_increases_with_injected_amplitude(scientific_report):
    # Common random numbers isolate amplitude response from noise draws.
    # This measures peak efficiency in a single bin rather than search VT.
    starts = np.arange(256.0)
    rates = []
    amplitudes = [0.0, 0.5 / 64, 2.0 / 64, 5.0 / 64]
    for amplitude in amplitudes:
        p = providers.Injection(providers.provider_sinusoid(12.0, amplitude), context())
        f, spec = make_spectrogram(p, starts, 1.0, 64.0, (10.0, 14.0), seed=218)
        pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=3.0)
        rates.append(np.count_nonzero(pf == 12.0) / len(starts))
    if scientific_report:
        scientific_report(
            "Peak selection efficiency vs synthetic sinusoid amplitude at 12 Hz; "
            "256 SFTs per amplitude, TFFT=1 s, sample rate=64 Hz, "
            "noise E[|SFT|^2]=1, common seed=218, threshold=3.",
            *[f"A0={a:.6g} (synthetic units): selected fraction={r:.4f} "
              f"({round(r*len(starts))}/{len(starts)} SFTs)"
              for a, r in zip(amplitudes, rates)],
            "Single-bin peak efficiency, not full-search detection efficiency.",
        )
    assert rates[0] < 0.12
    assert rates[2] > rates[0] + 0.35
    assert rates[3] > 0.95
    assert np.all(np.diff(rates) > 0)

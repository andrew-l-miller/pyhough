from types import SimpleNamespace

import numpy as np
import pytest

from pyhough import (
    FFTing as fft,
    inject,
    provider_injections as providers,
    time_conversions,
)


@pytest.mark.parametrize("typ", ["no", "flatcos", "tukey", "gauss"])
def test_window_mean_square_normalization(typ):
    w = fft.pswindow(typ, 128)
    assert w.shape == (128,)
    assert np.mean(w * w) == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(w, w[::-1], atol=1e-12)


@pytest.mark.parametrize("typ", ["bartlett", "hanning"])
def test_window_finite_length_approximate_normalization(typ):
    w = fft.pswindow(typ, 2048)
    assert np.mean(w * w) == pytest.approx(1.0, rel=0.003)
    np.testing.assert_allclose(w, w[::-1])


@pytest.mark.parametrize("typ", ["bartlett", "hanning"])
def test_odd_length_windows(typ):
    w = fft.pswindow(typ, 127)
    assert w.shape == (127,)
    np.testing.assert_array_equal(w, w[::-1])
    assert np.argmax(w) == 63
    assert np.isfinite(w).all()
    assert np.mean(w*w) == pytest.approx(1.0, rel=0.03)


def test_reconstruct_real_strain_without_nyquist_component():
    n = 128
    t = np.arange(n) / n
    strain = 0.2 + np.cos(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 7 * t)
    half = np.fft.fft(strain)[: n // 2]
    np.testing.assert_allclose(fft.get_original_strains(half), strain, atol=1e-12)


def test_band_indices_and_downsample_normalization():
    # 2-second SFT at 256 Hz; extract 40--48 Hz.
    dt = 1 / 256
    df = 0.5
    k1, k2, fr1, fr2, *_ = fft.get_sft_sps_and_f_inds(40.0, 48.0, 256, df, 1, 1)
    assert (k1, k2, fr1, fr2) == (80, 96, 40.0, 47.5)
    d, norm = fft.calc_dsfact(dt, 40.0, 48.0)
    dtnew, n = fft.get_downsampled_times_samps(dt, 256, d, np.zeros(k2 - k1))
    assert d == 32 and norm == 16
    assert n == 16 and dtnew == 1 / 8
    assert n * dtnew == pytest.approx(2.0)


def test_full_band_and_downsampled_injection_same_physical_amplitude():
    # In the analytical complex one-sided representation, the full-band
    # sample count is 256; the downsampled band is 16 samples.
    f0, amp = 42.0, 1e-3
    tc = np.arange(256) / 128
    full = inject.inject_sig_into_sft(
        amp * np.exp(2j * np.pi * f0 * tc), np.zeros(256, complex), 1.0
    )
    ds, norm = fft.calc_dsfact(1 / 256, 40.0, 48.0)
    dtnew, n = fft.get_downsampled_times_samps(1 / 256, 256, ds, np.zeros(16))
    reduced = inject.inject_sig_into_sft(
        amp * np.exp(2j * np.pi * (f0 - 40) * np.arange(n) * dtnew),
        np.zeros(n, complex),
        norm,
    )
    assert np.argmax(abs(full)) * 0.5 == pytest.approx(f0)
    assert 40 + np.argmax(abs(reduced)) * 0.5 == pytest.approx(f0)
    np.testing.assert_allclose(full[80:96], reduced, atol=1e-12)


@pytest.mark.parametrize("offset", [0.0, 1.0, -1.0])
def test_heterodyne_removes_modelled_drift_preserving_residual(monkeypatch, offset):
    # Avoid unrelated barycentric correction. A pure drifting analytic
    # signal is constructed using the same discrete phase convention,
    # with the expected residual calculated independently.
    monkeypatch.setattr(time_conversions, "tdt2tdb", lambda mjd: 0.0)
    n, dt = 256, 1 / 64
    t = np.arange(n) * dt
    f0, fdot = 8.0, 0.5
    f = f0 + offset + fdot * t
    phase = (
        2
        * np.pi
        * (
            np.arange(n) * (f0 + offset) * dt
            + fdot * dt**2 * np.arange(n) * (np.arange(n) + 1) / 2
        )
    )
    spectrum = np.fft.fft(np.exp(1j * phase))
    p = providers.provider_sinusoid_drift(f0, fdot, 1.0)
    y = fft.heterodyne_from_sft(spectrum, p, dt, 60000.0, n, 0.0, 0.0)
    assert np.argmax(abs(y)) / (n * dt) == pytest.approx(f0 + offset)
    assert np.max(abs(y)) == pytest.approx(n, rel=1e-12)
    assert np.sum(abs(y) ** 2) == pytest.approx(np.sum(abs(spectrum) ** 2))


def test_white_noise_sft_power_distribution(seeded_numpy):
    normd, normw, A = 0.25, 0.8, 2e-23
    sft, sps = fft.sub_whitenoise(30000, normd, normw, ampnoise=A)
    scaled = sft * normd * normw / A
    assert scaled.real.mean() == pytest.approx(0, abs=0.02)
    assert scaled.imag.mean() == pytest.approx(0, abs=0.02)
    p = abs(scaled) ** 2
    assert p.mean() == pytest.approx(1, abs=0.04)
    assert p.var() == pytest.approx(1, abs=0.09)
    assert np.median(p) == pytest.approx(np.log(2), abs=0.04)
    assert np.all(sps > 0)


def synthetic_header():
    return SimpleNamespace(
        tsamplu=1 / 128, tbase=8.0, red=1, gps_sec=1_300_000_000.0, normw=1.0
    )


def synthetic_sft():
    t = np.arange(1024) / 128
    rng = np.random.default_rng(82)
    x = 0.1 * rng.standard_normal(t.size) + np.cos(2 * np.pi * 12 * t)
    return np.fft.fft(x)[:512]


def test_fft_length_and_overlap():
    times, freqs, sfts, sps, power = fft.change_FFT_length(
        synthetic_sft(), synthetic_header(), 2.0, 10.0, 20.0, win=0
    )
    assert sfts.shape == sps.shape == power.shape == (128, len(times))
    assert len(freqs) == 128
    np.testing.assert_allclose(np.diff(times), 1.0)
    np.testing.assert_allclose(np.diff(freqs), 0.5)
    assert np.all(np.isfinite(power))


def test_bandlimited_frequency_axis_matches_spectrogram():
    times, freqs, sfts, sps, power = fft.change_FFT_length(
        synthetic_sft(), synthetic_header(), 2.0, 10.0, 20.0, band=True, win=0
    )
    assert len(freqs) == sfts.shape[0] == power.shape[0]
    np.testing.assert_allclose(freqs, np.arange(10.0, 20.0, 0.5))


@pytest.mark.parametrize("band,downsamp", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("white_noise", [False, True])
def test_skip_injection_into_zero_sft(band, downsamp, white_noise):
    ctx = providers.InjContext(
        inject.Source(0.0, 0.0, 0.0, 0.0), np.ones(10000), np.zeros(10000)
    )
    inj = providers.Injection(providers.provider_sinusoid(12.0, 1.0), ctx)
    times, f, sfts, sps, power = fft.change_FFT_length(
        np.zeros(512, complex),
        synthetic_header(),
        2.0,
        10.0,
        20.0,
        inj_provider=inj,
        band=band,
        downsamp=downsamp,
        white_noise=white_noise,
        win=0,
    )
    assert sfts.shape == sps.shape == power.shape == (len(f), len(times))
    assert np.all(sfts == 0)
    assert np.all(sps == 0)
    assert np.all(power == 0)


def test_heterodyne_with_fft_length_change_without_downsampling():
    p = providers.provider_sinusoid(12.0, 1.0)
    times, freqs, sfts, _, _ = fft.change_FFT_length(
        synthetic_sft(), synthetic_header(), 2.0, 10.0, 20.0, win=0, sour_to_het=p
    )
    assert sfts.shape == (len(freqs), len(times))


def test_injection_into_nonzero_synthetic_sfdb_reconstructs_amplitude():
    # Constant unity plus response, complex analytic injection in the
    # full stored one-sided spectrum. Subtract the exact no-injection
    # baseline, including window/overlap effects.
    sft = synthetic_sft()
    h = synthetic_header()
    ctx = providers.InjContext(
        inject.Source(0.0, 0.0, 0.0, 0.0), np.ones(10000), np.zeros(10000)
    )
    p = providers.Injection(providers.provider_sinusoid(12.0, 0.3), ctx)
    _, f, baseline, _, _ = fft.change_FFT_length(sft, h, 2.0, 10.0, 20.0, win=0)
    _, _, with_signal, _, _ = fft.change_FFT_length(
        sft, h, 2.0, 10.0, 20.0, inj_provider=p, win=0
    )
    delta = with_signal - baseline
    i = np.flatnonzero(f == 12.0)[0]
    np.testing.assert_allclose(np.abs(delta[i, :]), 0.3 * delta.shape[0], rtol=1e-11)
    np.testing.assert_allclose(np.delete(delta, i, axis=0), 0.0, atol=1e-9)


def test_heterodyned_track_into_peakmap_and_frequency_hough(monkeypatch):
    from pyhough import pm, hm

    monkeypatch.setattr(time_conversions, "tdt2tdb", lambda mjd: 0.0)
    n, dt = 256, 1 / 64
    starts = np.arange(10) * 4.0
    p = providers.provider_sinusoid_drift(8.0, 0.1, 1.0)
    cols = []
    for start in starts:
        t = start + np.arange(n) * dt
        sig = np.exp(1j * inject.phase_from_frequency(t, 8.0 + 0.1 * t))
        y = fft.heterodyne_from_sft(np.fft.fft(sig), p, dt, 60000.0, n, 0.0, start)
        cols.append(abs(y) ** 2)
    f = np.arange(n) / (n * dt)
    spec = np.column_stack(cols)
    # Place deterministic weak off-track peaks to define a nondegenerate
    # Hough range. Do not rely on random noise creating endpoints.
    spec[4, :] = 10.0
    spec[80, :] = 10.0
    pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(starts, f, spec, threshold=3.0)
    assert np.allclose(pf[pp > 1000], 8.0)
    k = np.array([-0.25, 0.0, 0.25])
    m = hm.hfdf_hough_fast(pt, pf, n * dt, k, 0.0)
    i = int(round((8.0 - min(pf)) * n * dt))
    assert m[1, i] >= len(starts) - 1
    assert m[1, i] > max(m[0, i], m[2, i])


def test_noise_amplitude_uses_median_over_log_two():
    from scipy.signal import medfilt

    _, _, sfts, sps, power = fft.change_FFT_length(
        synthetic_sft(), synthetic_header(), 2.0, 10.0, 20.0, win=0
    )
    median_power = np.column_stack([
        medfilt(np.abs(sft)**2, kernel_size=21) for sft in sfts.T
    ])
    np.testing.assert_allclose(sps**2, median_power / np.log(2), rtol=1e-12)
    np.testing.assert_allclose(power, np.abs(sfts)**2 * np.log(2) / median_power,
                               rtol=1e-12)


def test_gap_before_live_sft_still_recovers_injection(monkeypatch):
    # Exact gap in the central half of a synthetic original FFT. Taking an
    # FFT/IFFT round trip first would introduce roundoff in the zero samples.
    strains = np.zeros(1024)
    strains[512:768] = np.cos(2 * np.pi * 15 * np.arange(256) / 128)
    monkeypatch.setattr(fft, "get_original_strains", lambda sft: strains.copy())
    ctx = providers.InjContext(
        inject.Source(0.0, 0.0, 0.0, 0.0), np.ones(10000), np.zeros(10000)
    )
    inj = providers.Injection(providers.provider_sinusoid(12.0, 0.3), ctx)
    args = (np.zeros(512, complex), synthetic_header(), 2.0, 10.0, 20.0)
    _, f, base, _, _ = fft.change_FFT_length(*args, win=0)
    _, _, with_signal, sps, power = fft.change_FFT_length(*args, inj_provider=inj, win=0)
    assert np.all(with_signal[:, 0] == 0)
    assert np.all(sps[:, 0] == 0)
    assert np.all(power[:, 0] == 0)
    np.testing.assert_allclose(abs(with_signal[f == 12, 1:] - base[f == 12, 1:]),
                               0.3 * len(f), rtol=1e-11)


def test_matlab_frequency_band_half_bin_rounding():
    k1, k2, fr1, fr2, *_ = fft.get_sft_sps_and_f_inds(71, 169, 1024, 2, 1, 1)
    assert (k1, k2, fr1, fr2) == (35, 85, 70, 168)
    np.testing.assert_array_equal(np.arange(1024)[k1:k2]*2, np.arange(70, 170, 2))

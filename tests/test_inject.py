import numpy as np
import pytest

from pyhough import inject


@pytest.mark.parametrize("dt", [0.125, 0.0625])
def test_phase_from_constant_frequency(dt):
    t = 10.0 + np.arange(64) * dt
    f0 = 2.375
    phase = inject.phase_from_frequency(t, np.full_like(t, f0))
    np.testing.assert_allclose(
        np.exp(1j * phase), np.exp(2j * np.pi * f0 * (t - t[0])), atol=1e-12
    )


@pytest.mark.parametrize("n", [64, 128])
def test_bin_centred_injection_amplitude_and_power(n):
    t = np.arange(n) / n
    k, amp, norm = 7, 0.25, 1.7
    zero = np.zeros(n, dtype=complex)
    original = zero.copy()
    sft = inject.inject_into_sft(t, np.full(n, k), np.full(n, amp), zero, norm)
    expected = np.zeros(n, complex)
    expected[k] = n * amp * norm
    np.testing.assert_allclose(sft, expected, atol=1e-11)
    np.testing.assert_array_equal(zero, original)
    doubled = inject.inject_into_sft(t, np.full(n, k), np.full(n, 2 * amp), zero, norm)
    np.testing.assert_allclose(np.abs(doubled) ** 2, 4 * np.abs(sft) ** 2, atol=1e-12)


def test_zero_amplitude_and_superposition():
    t = np.arange(32) / 32
    background = np.arange(32) + 1j * np.arange(32)[::-1]
    signal = np.exp(2j * np.pi * 4 * t)
    np.testing.assert_array_equal(
        inject.inject_sig_into_sft(np.zeros(32), background, 1.0), background
    )
    np.testing.assert_allclose(
        inject.inject_sig_into_sft(signal, background, 2.0),
        background + 2 * np.fft.fft(signal),
    )


def test_half_bin_leakage_matches_rectangular_window():
    n = 128
    f = 12.5
    y = inject.inject_sig_into_sft(
        np.exp(2j * np.pi * f * np.arange(n) / n), np.zeros(n, complex), 1.0
    )
    expected = np.abs(
        np.sin(np.pi * (f - np.arange(n))) / np.sin(np.pi * (f - np.arange(n)) / n)
    )
    np.testing.assert_allclose(np.abs(y), expected, atol=1e-10)
    assert abs(y[12]) == pytest.approx(abs(y[13]))
    assert np.sum(abs(y) ** 2) == pytest.approx(n * n)


@pytest.mark.parametrize("cosiota", [-1.0, -0.4, 0.0, 0.4, 1.0])
@pytest.mark.parametrize("psi", [-45.0, 0.0, 30.0])
def test_polarisation_norm_and_ellipticity(cosiota, psi):
    source = inject.Source(30.0, -20.0, psi, cosiota)
    assert source.eta == pytest.approx(-2 * cosiota / (1 + cosiota**2))
    assert abs(source.Hp()) ** 2 + abs(source.Hc()) ** 2 == pytest.approx(1.0)


@pytest.mark.parametrize("detector", [inject.ligoh, inject.ligol])
def test_sidereal_response_is_real_for_linear_polarization_and_has_five_harmonics(
    detector,
):
    n = 128
    y = inject.sidereal_lf_series(30.0, -20.0, 0.0, 0.0, detector(), n)
    assert y.shape == (n,)
    np.testing.assert_allclose(y.imag, 0.0, atol=1e-13)
    fft = np.fft.fft(y)
    np.testing.assert_allclose(fft[3:-2], 0.0, atol=1e-11)
    assert np.linalg.norm(y) > 0
    # Shifting source RA by one quarter period shifts the sampled response.
    shifted = inject.sidereal_lf_series(120.0, -20.0, 0.0, 0.0, detector(), n)
    np.testing.assert_allclose(shifted, np.roll(y, n // 4), atol=1e-12)


def test_sidereal_indices_wrap_and_ranges():
    np.testing.assert_array_equal(
        inject.sidereal_bin_indices(
            np.array([-6.0, 0.0, 6.0, 12.0, 18.0, 24.0, 30.0]), 5
        ),
        [3, 0, 1, 2, 3, 0, 1],
    )
    with pytest.raises(ValueError):
        inject.sidereal_bin_indices(np.array([0.0]), 1)


def test_random_orientation_is_isotropic(seeded_numpy):
    draws = np.array([inject.random_sky_deg() for _ in range(2000)])
    u = np.sin(np.deg2rad(draws[:, 1]))
    cosi = np.array([inject.random_cosiota() for _ in range(2000)])
    psi = np.array([inject.random_psi() for _ in range(2000)])
    assert np.all((draws[:, 0] >= 0) & (draws[:, 0] < 360))
    assert (
        np.all(abs(draws[:, 1]) <= 90)
        and np.all(abs(cosi) <= 1)
        and np.all(abs(psi) <= 90)
    )
    assert abs(u.mean()) < 0.06 and abs(cosi.mean()) < 0.06
    assert np.mean(u * u) == pytest.approx(1 / 3, abs=0.035)


def test_linear_frequency_phase_converges_to_continuous_integral():
    # Right-endpoint integration accumulates a known O(dt) error.
    # Test convergence without demanding exact continuous integration at finite dt.
    f0, fdot = 2.0, 0.05
    errors = []
    for n in (64, 128, 256):
        t = np.linspace(0, 1, n + 1)
        phase = inject.phase_from_frequency(t, f0 + fdot * t)
        true = 2 * np.pi * (f0 * t + 0.5 * fdot * t * t)
        errors.append(np.max(abs(np.exp(1j * phase) - np.exp(1j * true))))
    assert errors[1] < errors[0] * 0.51
    assert errors[2] < errors[1] * 0.51

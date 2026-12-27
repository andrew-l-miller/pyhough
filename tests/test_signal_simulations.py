import numpy as np
import pytest

from pyhough import signal_simulations as sim

H0 = 2.5e-23


def test_sinusoidal_signal():
    t = np.linspace(0, 10, 21)
    a, f = sim.simulate_sinusoid(t, 100.0, H0)
    np.testing.assert_array_equal(f, np.full(t.shape, 100.0))
    np.testing.assert_array_equal(a, np.full(t.shape, H0))


@pytest.mark.parametrize("fdot", [-0.01, 0.0, 0.01])
def test_linear_drift(fdot):
    t = np.linspace(0, 10, 101)
    a, f = sim.simulate_sinusoid_with_drift(t, 100.0, fdot, H0)
    np.testing.assert_allclose(f, 100 + fdot * t)
    np.testing.assert_allclose(a / H0, (f / 100) ** 2)


def test_cw_doppler_frequency_and_intrinsic_amplitude():
    t = np.arange(5.0)
    # Source at RA=0, declination=0: line of sight along x.
    v = np.column_stack(
        (np.linspace(-1e-4, 1e-4, t.size), np.full(t.size, 5e-4), np.zeros(t.size))
    )
    a, f = sim.simulate_cw(t, 100.0, -0.01, 0.0, 0.0, H0, v)
    intrinsic = 100 - 0.01 * t
    np.testing.assert_allclose(f, intrinsic * (1 + v[:, 0]), rtol=1e-13)
    np.testing.assert_allclose(a / H0, (intrinsic / 100) ** 2, rtol=1e-13)


@pytest.mark.parametrize(
    "n, exponent, sign", [(3.0, 2, -1), (5.0, 2, -1), (7.0, 3, -1), (11 / 3, 2 / 3, 1)]
)
def test_power_law_linearization_and_amplitude(n, exponent, sign):
    f0 = 100.0
    k = 0.06 / f0**n  # magnitude of initial fdot
    t = np.linspace(0, 20, 101)
    a, f = sim.simulate_power_law(t, f0, k, n, H0)
    np.testing.assert_allclose(f[0], f0, rtol=1e-13)
    np.testing.assert_allclose(
        f ** (1 - n), f0 ** (1 - n) - sign * (n - 1) * k * t, rtol=1e-12, atol=0
    )
    assert np.all(sign * np.diff(f) > 0)
    np.testing.assert_allclose(a / H0, (f / f0) ** exponent, rtol=1e-12)


def test_exponential_spindown():
    t = np.arange(12.0)
    a, f = sim.simulate_power_law(t, 100.0, 0.002, 1.0, H0)
    np.testing.assert_allclose(np.log(f / 100), -0.002 * t, atol=1e-14)
    np.testing.assert_allclose(a / H0, (f / 100) ** 2)


@pytest.mark.parametrize("order", [0, 1, 1.5, 2, 2.5, 3, 3.5])
@pytest.mark.parametrize("m1,m2", [(0.03, 0.03), (0.1, 0.005)])
def test_pn_newtonian_limit_mass_exchange_and_monotonicity(order, m1, m2):
    tau = np.array([1e5, 1e4, 1e3, 100.0])
    f, f0, df = sim.cbc_calc_pn_freq(m1, m2, tau, order)
    # Independent leading-order chirp mass/frequency expression.
    mc = (m1 * m2) ** (3 / 5) / (m1 + m2) ** (1 / 5)
    expected = (
        (5 / (256 * tau)) ** (3 / 8)
        / np.pi
        * (6.67430e-11 * 1.9885e30 * mc / 299792458.0**3) ** (-5 / 8)
    )
    np.testing.assert_allclose(f0, expected, rtol=2e-12)
    np.testing.assert_allclose(
        f, sim.cbc_calc_pn_freq(m2, m1, tau, order)[0], rtol=1e-13
    )
    np.testing.assert_allclose(df, np.abs(f - f0))
    assert np.all(np.isfinite(f)) and np.all(np.diff(f) > 0)
    assert abs(f[0] / f0[0] - 1) < 0.01
    # Time-domain wrapper must use tc-t, not t itself.
    a, f_wrapped = sim.simulate_cbc_pn(1e6 - tau, m1, m2, 1e6, H0, order)
    np.testing.assert_allclose(f_wrapped, f)
    # Current amplitude contract is constant, not a physical PN amplitude.
    np.testing.assert_allclose(a / H0, 1.0)


def test_unsupported_pn_order():
    with pytest.raises(ValueError, match="order"):
        sim.cbc_calc_pn_freq(0.1, 0.01, np.array([100.0]), 2.25)


@pytest.mark.parametrize("tau", [0.0, -1.0, np.nan, np.inf, [100.0, 0.0]])
def test_pn_rejects_nonpositive_time_to_merger(tau):
    with pytest.raises(ValueError, match="strictly positive"), np.errstate(all="ignore"):
        sim.cbc_calc_pn_freq(0.1, 0.01, tau)


def test_1pn_coefficient_against_published_expression():
    # Re-expand Eq. (316) for frequency, truncating at 1PN as in MATLAB.
    m1, m2 = 0.1, 0.03
    nu = m1 * m2 / (m1 + m2) ** 2
    theta = np.array([1000.0, 10000.0])
    tau = theta * 5 * 6.67430e-11 * (m1 + m2) * 1.9885e30 / (nu * 299792458.0**3)
    f, fN, _ = sim.cbc_calc_pn_freq(m1, m2, tau, order=1.0)
    actual = (f / fN - 1) * theta**0.25
    expected = 1.5*(743 / 4032 + 11 * nu / 48)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("order", [1.5, 2.0, 2.5, 3.0, 3.5])
def test_incremental_pn_coefficients_against_published_expression(order):
    # Difference successive strictly truncated frequency expansions.
    # The cross terms below are required by the re-expansion of x**(3/2).
    m1, m2 = 0.1, 0.03
    nu = m1 * m2 / (m1 + m2) ** 2
    theta = np.array([1000.0, 3000.0])
    tau = theta * 5 * 6.67430e-11 * (m1 + m2) * 1.9885e30 / (nu * 299792458.0**3)
    a2 = 743 / 4032 + 11 * nu / 48
    a3 = -np.pi / 5
    a4 = 19583 / 254016 + 24401 * nu / 193536 + 31 * nu**2 / 288
    a5 = np.pi * (-11891 / 53760 + 109 * nu / 1920)
    expected = {
        1.5: -np.pi / 5,
        2.0: 19583 / 254016 + 24401 * nu / 193536 + 31 * nu**2 / 288,
        2.5: np.pi * (-11891 / 53760 + 109 * nu / 1920),
        3.0: (
            -10052469856691 / 6008596070400
            + np.pi**2 / 6
            + 107 * np.euler_gamma / 420
            - 107 * np.log(theta / 256) / 3360
            + (3147553127 / 780337152 - 451 * np.pi**2 / 3072) * nu
            - 15211 * nu**2 / 442368
            + 25565 * nu**3 / 331776
        ),
        3.5: np.pi
        * (-113868647 / 433520640 - 31821 * nu / 143360 + 294941 * nu**2 / 3870720),
    }[order]
    f, f0, _ = sim.cbc_calc_pn_freq(m1, m2, tau, order)
    prev = sim.cbc_calc_pn_freq(m1, m2, tau, order - 0.5)[0]
    actual = ((f - prev) / f0) * theta ** (order / 4)
    cross = {1.5: 0, 2.: 3/8*a2**2, 2.5: 3/4*a2*a3,
             3.: 3/4*a2*a4+3/8*a3**2-a2**3/16,
             3.5: 3/4*a2*a5+3/4*a3*a4-3/16*a2**2*a3}[order]
    np.testing.assert_allclose(actual, 1.5*expected+cross, rtol=1e-9, atol=1e-10)

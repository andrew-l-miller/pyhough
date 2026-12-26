import numpy as np
import pytest

from pyhough import physics, signal_simulations

# Independent SI expressions, not inverses implemented by the package.
G, C, MSUN = 6.67430e-11, 299792458.0, 1.9885e30


@pytest.mark.parametrize("mc", [0.01, 0.03, 0.1, 1.4])
def test_newtonian_binary_scales(mc):
    f = np.array([71.0, 100.0, 169.0])
    k = (96 / 5) * np.pi ** (8 / 3) * (G * MSUN * mc / C**3) ** (5 / 3)
    tau = 5 / 256 * (G * MSUN * mc / C**3) ** (-5 / 3) * (np.pi * f) ** (-8 / 3)
    np.testing.assert_allclose(physics.calc_k(mc), k, rtol=1e-12, atol=0)
    np.testing.assert_allclose(physics.calc_mc_with_k(k), mc, rtol=1e-12)
    np.testing.assert_allclose(
        physics.calc_fdot_chirp(mc, f), k * f ** (11 / 3), rtol=1e-12
    )
    np.testing.assert_allclose(physics.calc_time_to_coalescence(mc, f), tau, rtol=1e-12)
    np.testing.assert_allclose(
        tau * physics.calc_fdot_chirp(mc, f), 3 * f / 8, rtol=1e-12
    )


@pytest.mark.parametrize("n", [1.0, 3.0, 5.0, 7.0, 11 / 3])
def test_frequency_coordinate_roundtrip(n):
    f = np.array([71.0, 100.0, 169.0])
    x = np.log(f) if n == 1 else f ** (1 - n)
    np.testing.assert_allclose(physics.get_x0_from_f0(f, n), x, rtol=1e-13, atol=0)
    np.testing.assert_allclose(physics.get_f0_from_x0(x, n), f, rtol=1e-13)


@pytest.mark.parametrize("dt", [-50.0, 0.0, 50.0])
def test_reference_epoch_shift_for_inspiral(dt):
    n = 11 / 3
    k = 1.7e-9
    x0 = 100.0 ** (1 - n)
    x = physics.shift_x0_by_time(x0, k, dt, n)
    np.testing.assert_allclose(x, x0 - (n - 1) * k * dt, rtol=1e-14)
    np.testing.assert_allclose(physics.shift_x0_by_time(x, k, -dt, n), x0)


@pytest.mark.parametrize("n", [1.0, 3.0, 5.0, 7.0, 11/3])
def test_reference_epoch_shift_matches_injected_model(n):
    f0, k = 100.0, 0.02 / 100.0**n
    dt = np.array([-20.0, 0.0, 20.0])
    _, f = signal_simulations.simulate_power_law(dt, f0, k, n, 1.0)
    x0 = physics.get_x0_from_f0(f0, n)
    x = physics.shift_x0_by_time(x0, k, dt, n)
    recovered = physics.get_f0_from_x0(x, n)
    np.testing.assert_allclose(recovered, f, rtol=1e-13)
    if n != 11/3:
        assert recovered[-1] < f0 < recovered[0]
    else:
        assert recovered[0] < f0 < recovered[-1]

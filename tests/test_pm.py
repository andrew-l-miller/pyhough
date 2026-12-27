import numpy as np
import pytest

from pyhough import pm


def test_peakmap_exact_indices_threshold_and_empty_columns():
    t = np.array([0.0, 2.0, 4.0])
    f = np.arange(100.0, 107.0)
    spec = np.array(
        [
            [0.0, 0.0, 0.0],
            [5.0, 1.0, 3.0],
            [0.0, 1.0, 0.0],
            [4.0, 2.0, 5.0],
            [0.0, 2.0, 5.0],
            [6.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    times, freqs, powers, index = pm.make_peakmap_from_spectrogram(
        t, f, spec, threshold=3
    )
    # Edge bins excluded, threshold strictly exceeded, ties rejected.
    np.testing.assert_array_equal(times, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(freqs, [101.0, 103.0, 105.0])
    np.testing.assert_array_equal(powers, [5.0, 4.0, 6.0])
    np.testing.assert_array_equal(index, [0, 3, 3, 3])


def test_peakmap_single_peak_keeps_vector_shape():
    times, freqs, powers, index = pm.make_peakmap_from_spectrogram(
        np.array([0.0]), np.arange(3.0), np.array([[0.0], [4.0], [0.0]])
    )
    assert times.shape == freqs.shape == powers.shape == (1,)
    np.testing.assert_array_equal(times, [0.0])
    np.testing.assert_array_equal(freqs, [1.0])
    np.testing.assert_array_equal(powers, [4.0])
    assert index == [0, 1]


def test_peakmap_no_peaks():
    times, freqs, powers, index = pm.make_peakmap_from_spectrogram(
        np.arange(2.0), np.arange(5.0), np.zeros((5, 2))
    )
    assert times.size == freqs.size == powers.size == 0
    assert index == [0, 0, 0]


def test_simulated_spectrogram_has_peakmap_axis_order(seeded_numpy):
    spec = pm.simulate_spectrogram(5, 8)
    assert spec.shape == (8, 5)
    times, freqs, powers, index = pm.make_peakmap_from_spectrogram(
        np.arange(5.0), np.arange(8.0), spec, threshold=0.0,
    )
    assert len(index) == 6
    assert times.shape == freqs.shape == powers.shape == (index[-1],)


def test_simulated_exponential_power_and_peak_probability(seeded_numpy):
    # Independent columns and widely spaced local maxima prevent adjacent
    # triplets from being treated as independent Bernoulli samples.
    threshold = 2.5
    rng = np.random.default_rng(628)
    p = rng.exponential(size=(3, 20000))
    selected = (p[1] > threshold) & (p[1] > p[0]) & (p[1] > p[2])
    q = np.exp(-threshold)
    expected = q - q * q + q**3 / 3
    actual = np.array(
        [bool(pm.select_local_max(p[:, j], threshold)) for j in range(p.shape[1])]
    )
    np.testing.assert_array_equal(actual, selected)
    assert actual.mean() == pytest.approx(
        expected, abs=5 * np.sqrt(expected * (1 - expected) / len(actual))
    )
    raw = pm.simulate_spectrogram(100, 200, mu=2)
    assert raw.mean() == pytest.approx(2, abs=0.07)


def test_empirical_probability_with_veto_and_empty_sft():
    weights = np.array([1, 0, 1, 1, 0, 0])
    index = np.array([0, 3, 3, 5, 6])
    np.testing.assert_array_equal(
        pm.calc_p0_empirical(weights, index, 10), [0.2, 0.0, 0.1, 0.0]
    )


def test_doppler_removal_corrects_each_sft():
    vector = np.array([1.0, 0.0, 0.0])
    v = np.array([[1e-4, -2e-4], [0.0, 0.0], [0.0, 0.0]])
    t = np.array([0.0, 0.0, 1.0])
    intrinsic = np.array([100.0, 102.0, 103.0])
    observed = intrinsic * np.array([1.0001, 1.0001, 0.9998])
    corrected = pm.remove_doppler_from_peakmap(t, observed, [0, 2, 3], vector, v, 2)
    np.testing.assert_allclose(corrected, intrinsic, rtol=1e-13)


def test_sky_coordinate_units():
    np.testing.assert_allclose(pm.astro2rect([90.0, 0.0], 0), [0, 1, 0], atol=1e-15)
    np.testing.assert_allclose(
        pm.astro2rect([np.pi / 2, 0.0], 1), [0, 1, 0], atol=1e-15
    )


def test_matlab_band_edge_peakmap():
    # Strict one-sided edge maxima, no threshold equality or plateau peaks.
    t = np.arange(3.)
    f = np.arange(70., 80., 2.)
    spec = np.array([[5., 3., 4.], [1., 1., 4.], [4., 0., 0.],
                     [0., 1., 1.], [6., 3., 0.]])
    times, freqs, powers, index = pm.make_peakmap_from_spectrogram(
        t, f, spec, threshold=3, include_edges=True)
    np.testing.assert_array_equal(times, [0., 0., 0.])
    np.testing.assert_array_equal(freqs, [70., 74., 78.])
    np.testing.assert_array_equal(powers, [5., 4., 6.])
    assert index == [0, 3, 3, 3]
    assert pm.select_local_max(spec[:, 0], 3) == [2]

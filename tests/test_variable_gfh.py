"""Independent regression/reference and null tests for multi-resolution GFH."""
import unittest

import numpy as np

from pyhough.variable_gfh import make_band, make_grid, recommend_fft_durations, variable_fft_gfh


def brute_force(bands, gridx, gridk, epoch, n, guard):
    """Direct track evaluation in physical frequency; no interval accumulation."""
    maps = np.zeros((4, len(gridk), len(gridx)))
    for i, k in enumerate(gridk):
        for j, x0 in enumerate(gridx):
            for b in bands:
                for it, time in enumerate(b.times):
                    x = x0 - (n-1)*k*(time-epoch)
                    if x <= 0:
                        continue
                    if guard:
                        ends = x + np.array([-1, 1])*(n-1)*k*b.duration/2
                        if np.any(ends <= 0):
                            continue
                        f_ends = ends**(1/(1-n))
                        if f_ends.min() < b.low or f_ends.max() >= b.high:
                            continue
                    f = x**(1/(1-n))
                    match = np.flatnonzero((b.lower <= f) & (f < b.upper))
                    if not len(match):
                        continue
                    p, w = b.probability[it], b.weights[it]
                    maps[:, i, j] += [w*b.values[match[0], it], w*p,
                                      w*w if b.mode == "power" else w*w*p*(1-p), 1]
    return maps


class VariableGFHTests(unittest.TestCase):
    def test_direct_reference_both_modes(self):
        rng = np.random.default_rng(22)
        n = 11/3
        for mode in ("peaks", "power"):
            bands = []
            for lo, hi, T in [(20, 30, 2), (30, 48, 0.5)]:
                f = np.arange(lo-2/T, hi+3/T, 1/T)
                t = np.arange(3, 23, T/2)
                power = rng.exponential(size=(len(f), len(t)))
                valid = np.ones(len(t), dtype=bool)
                valid[2] = False
                power[:, 2] = np.nan  # explicitly excluded SFT
                args = {"p0": np.linspace(.05, .12, len(t))} if mode == "peaks" else {}
                bands.append(make_band(t, f, power, T, lo, hi, mode=mode,
                                       valid=valid, weights=rng.uniform(.2, 2, len(t)), **args))
            gx = np.linspace(45.37**(1-n), 22.13**(1-n), 29)
            gk = np.linspace(1.23e-6, 2.37e-6, 4)
            for guard in (False, True):
                r = variable_fft_gfh(bands, gx, gk, epoch=12.7, n=n, guard_crossings=guard)
                expected = brute_force(bands, gx, gk, 12.7, n, guard)
                np.testing.assert_allclose([r.counts, r.mu, r.variance, r.n_terms],
                                           expected, atol=1e-10)
                test = expected[2] > 0
                np.testing.assert_allclose(r.cr[test],
                    ((expected[0]-expected[1])[test]/np.sqrt(expected[2][test])), atol=1e-10)
                self.assertTrue(np.all(np.isnan(r.cr[~test])))

    def test_fixed_fft_reference_and_padding(self):
        # Single resolution, stationary tracks, and a hand-computable peakmap.
        f = np.arange(28, 64, 2.)
        power = np.ones((len(f), 3))
        power[[1, 16], :] = 7
        b = make_band([1, 2, 3], f, power, .5, 30, 60.5, p0=.1)
        x = np.array([60., 46., 30.])**-1
        r = variable_fft_gfh([b], x, [0], n=2)
        np.testing.assert_allclose(r.counts, [[3, 0, 3]])
        np.testing.assert_allclose(r.mu, .3)
        np.testing.assert_allclose(r.variance, .27)
        np.testing.assert_array_equal(r.n_terms, 3)
        self.assertEqual(len(b.lower), 16)

    def test_half_open_boundary_and_crossing_guard(self):
        f = np.arange(18, 43.)
        t = np.array([0.])
        a = make_band(t, f, np.ones((len(f), 1)), 1, 20, 30, p0=.1)
        b = make_band(t, f, np.ones((len(f), 1)), 1, 30, 40, p0=.1)
        x = np.array([1./30])
        r = variable_fft_gfh([a,b], x, [0.], n=2)
        self.assertEqual(r.n_terms.item(), 1)
        r = variable_fft_gfh([a,b], x, [0.001], n=2)
        self.assertEqual(r.n_terms.item(), 0)
        r = variable_fft_gfh([a,b], x, [0.001], n=2, guard_crossings=False)
        self.assertEqual(r.n_terms.item(), 1)

    def test_signal_recovery(self):
        n = 11/3
        k = (22.**(1-n)-45.**(1-n))/((n-1)*60)
        x0 = 22.**(1-n)
        bands = []
        for low, high, T in [(20,30,2), (30,48,.5)]:
            f = np.arange(low-2/T, high+3/T, 1/T)
            t = np.arange(T/2, 60-T/2, T/2)
            track = (x0-(n-1)*k*t)**(1/(1-n))
            power = np.ones((len(f),len(t)))
            index = np.argmin(abs(f[:,None]-track[None,:]),axis=0)
            power[index, np.arange(len(t))] = 10.
            bands.append(make_band(t, f, power, T, low, high, p0=.075))
        gx = x0 + np.linspace(-1,1,41)*2e-5
        gk = k*np.linspace(.75,1.25,41)
        r = variable_fft_gfh(bands, gx, gk)
        j = len(gx)//2
        i = len(gk)//2
        self.assertGreater(r.n_terms[i,j], 40)
        self.assertAlmostEqual(r.counts[i,j], r.n_terms[i,j])
        self.assertGreater(r.cr[i,j], 15)
        self.assertGreaterEqual(r.cr[i,j], .9*np.nanmax(r.cr))

    def test_independent_noise(self):
        # Independent exponential powers: analytical p0 includes local maxima.
        # Replicate independent trials in disjoint time ranges at k=0, using
        # two durations in two separate frequency bands. One test per band.
        rng = np.random.default_rng(921)
        p = np.exp(-2.5)-np.exp(-5)+np.exp(-7.5)/3
        # Different durations contribute to the same test via a chirping track.
        n = 11/3
        x0 = 22.**(1-n)
        k = (x0-42.**(1-n))/((n-1)*36)
        crs = []
        for _ in range(450):
            bands = []
            for lo, hi, T in [(20,30,2.), (30,45,.5)]:
                f = np.arange(lo-2/T,hi+3/T,1/T)
                # Independent FFTs in this test -- no overlap.
                t = np.arange(T/2, 36, T)
                power = rng.exponential(size=(len(f),len(t)))
                bands.append(make_band(t,f,power,T,lo,hi,p0=p))
            r = variable_fft_gfh(bands, [x0], [k])
            crs.append(r.cr.item())
        self.assertLess(abs(np.mean(crs)), .18)
        self.assertTrue(.78 < np.std(crs) < 1.22)
        print(f"Independent noise: mean CR={np.mean(crs):.3f}, std={np.std(crs):.3f}")

    def test_hann_overlap_noise_diagnostic(self):
        # Both resolutions are derived from the SAME Gaussian strain.
        # Estimate probabilities from independent training data; neighbouring
        # Hann-windowed frequency bins are correlated, so the exponential-bin
        # local-maximum formula is not exact for this test.
        from scipy.signal import spectrogram
        rng = np.random.default_rng(1234)
        fs = 128
        n = 11/3
        x0 = 22.**(1-n)
        k = (x0-42.**(1-n))/((n-1)*36)
        settings = [(20,30,2.), (30,45,.5)]
        def build(strain, setting, p0=None):
            lo,hi,T = setting
            f,t,power = spectrogram(strain, fs=fs, window="hann",
                nperseg=int(fs*T), noverlap=int(fs*T/2), detrend=False)
            return make_band(t,f,power/(2/fs),T,lo,hi,p0=p0)

        p0 = [build(rng.normal(size=fs*360), cfg).probability.mean()
              for cfg in settings]
        cr = []
        for _ in range(300):
            strain = rng.normal(size=fs*36)
            bands = [build(strain,cfg,p) for cfg,p in zip(settings,p0)]
            cr.append(variable_fft_gfh(bands,[x0],[k]).cr.item())
        mean,std = np.mean(cr),np.std(cr)
        print(f"Hann overlap (diagnostic): mean CR={mean:.3f}, std={std:.3f}; p0={p0}")
        # Broad smoke-test bounds, not a proof of calibrated significance.
        self.assertLess(abs(mean), .35)
        self.assertTrue(.65 < std < 1.35)

    def test_grid_spacing_and_checks(self):
        t = np.arange(10.)
        f = np.arange(18,43.)
        b = make_band(t, f, np.ones((len(f),len(t))), 1., 20,40,p0=.1)
        gx,gk = make_grid([b], 1e-6, 1.05e-6, epoch=5)
        self.assertTrue(np.all(np.diff(gx)>0))
        self.assertTrue(np.all(np.diff(gk)>0))
        d = recommend_fft_durations([10,20,40,60],1e-6)
        self.assertTrue(np.all(np.diff(d)<=0))
        self.assertTrue(np.all(d*d*1e-6*np.array([20,40,60])**(11/3)<=1))
        with self.assertRaises(ValueError):
            variable_fft_gfh([b,b],gx,gk)
        with self.assertRaises(ValueError):
            make_band(t,f,np.ones((len(f),len(t))),1,18,40)
        with self.assertRaises(ValueError):
            make_grid([b],1e-6,1.05e-6,5,max_cells=1)


if __name__ == "__main__":
    unittest.main()

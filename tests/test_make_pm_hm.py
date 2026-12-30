import numpy as np

from pyhough import pm, hm


def test_make_pm_hm():
    rng = np.random.default_rng(42)
    tfft = 8.0
    times = np.arange(32) * tfft
    freqs = 100.0 + np.arange(64) / tfft
    spec = rng.exponential(size=(len(freqs), len(times)))
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(times, freqs, spec)
    assert pt.shape == pf.shape == pp.shape
    assert len(index) == len(times) + 1 and index[-1] == len(pf)
    assert np.all((pf >= freqs[0]) & (pf <= freqs[-1]))
    sdgrid = hm.make_sd_grid(0.0, 1 / (tfft * (times[-1] - times[0])))
    hmap = hm.hfdf_hough_fast(pt, pf, tfft, sdgrid, t0=0.0)
    assert hmap.shape == (len(sdgrid), int(np.rint((pf.max() - pf.min()) * tfft)) + 1)
    assert hmap.max() > 0

import numpy as np
import pytest

from pyhough import FFTing, inject, time_conversions
from pyhough.pbh_injections import MatlabPBHInjection


def source(gps, k=1e-8):
    return dict(n=11/3, f0=71.25, h0=1e-22, kn=k,
                t00=float(time_conversions.gps2mjd(gps)),
                a=10., d=-20., psi=30., cosiota=0.5)


def test_physical_scale_and_fft_injection_convention():
    gps = 1368983715
    freqs = np.arange(70., 170., 2.)
    h = source(gps, k=0.)
    injection = MatlabPBHInjection(h, gps, freqs, (71,169), 1/4096, "H")
    samples = injection.samples(gps)
    np.testing.assert_allclose(samples["fsss"], h["f0"], rtol=0, atol=0)
    np.testing.assert_allclose(samples["simamps"], h["h0"]*1e20)
    dt = 1/98
    np.testing.assert_allclose(np.diff(samples["tt"]), dt)
    np.testing.assert_allclose(samples["NORM"], 4096/98/2)
    # Parseval verifies the full complex increment, including the downsampling
    # and the real-to-analytic FFT convention.
    np.testing.assert_allclose(np.sum(abs(samples["sim"])**2),
                               len(freqs)*samples["NORM"]**2*np.sum(abs(samples["signal_t_ref"])**2))
    noise = np.ones(len(freqs), complex)
    python_result = injection.add_to_sft(np.sqrt(2)*noise, gps, samples=samples)
    np.testing.assert_allclose(python_result/np.sqrt(2)-noise, samples["sim"], atol=1e-15)
    np.testing.assert_array_equal(injection.add_to_sft(np.zeros_like(noise), gps), 0.)


def test_source_clock_across_master_boundary():
    gps = 1368983715
    h = source(gps)
    injection = MatlabPBHInjection(h, gps, np.arange(70.,170.,2.), (71,169), 1/4096, "L")
    # The second master begins 294 seconds after the search start;
    # the signal must not restart at its initial frequency.
    late = injection.samples(gps+294)
    dt = float((time_conversions.gps2mjd(gps+294)-time_conversions.gps2mjd(gps))*86400)
    np.testing.assert_allclose(late["tt"][0], dt+time_conversions.tdt2tdb(time_conversions.gps2mjd(gps+294)))
    expected = (h["f0"]**(-8/3)-(8/3)*h["kn"]*late["tt"][0])**(-3/8)
    np.testing.assert_allclose(late["fsss"][0], expected)
    assert late["fsss"][0] > h["f0"]
    with pytest.raises(ValueError, match="epoch"):
        MatlabPBHInjection(h,gps+1,np.arange(70.,170.,2.),(71,169),1/4096,"H")


def test_pn_gated_matlab_fft_and_source_epoch():
    from pyhough import physics
    from pyhough.pbh_pn import initialize_pn_source
    gps=1368983715
    h=source(gps,k=physics.calc_k(.09))
    h["mc"]=.09
    h=initialize_pn_source(h,3.5,1,169)
    freqs=np.arange(70.,170.,2.)
    inj=MatlabPBHInjection(h,gps,freqs,(71,169),1/4096,"H")
    assert np.any(inj.samples(gps+10)["sim"])
    after=inj.samples(gps+np.ceil(h["signal_duration"])+2)
    np.testing.assert_array_equal(after["simamps"],0)
    np.testing.assert_array_equal(after["sim"],0)
    assert np.isfinite(after["fsss"]).all()
    # For an explicit bounded source, the phase clock is the source epoch.
    shifted=MatlabPBHInjection(h,gps+10,freqs,(71,169),1/4096,"H")
    np.testing.assert_array_equal(shifted.samples(gps+10)["sim"],inj.samples(gps+10)["sim"])

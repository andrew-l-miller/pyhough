"""Boundary and reference-epoch tests independent of the FFT machinery."""
import numpy as np
from pyhough import time_conversions as tc
from pyhough.pbh_heterodyne import (
    HeterodyneCoalescenceError, HeterodyneWindowError, frequency_track,
    validate_heterodyne_window, band_limited_duration, complete_sft_mask, phase_time,
)


def test_frequency_boundary():
    f0,n,tcoal=100.,11/3,100.
    k=1/((n-1)*f0**(n-1)*tcoal)
    assert np.all(np.isfinite(frequency_track([0,99],f0,k,n)))
    for t in (100.,101.,[0.,99.,101.],np.nan):
        np.testing.assert_raises(HeterodyneCoalescenceError,frequency_track,t,f0,k,n)
    np.testing.assert_array_equal(frequency_track([0,200],f0,0,n),[f0,f0])


def test_planned_window():
    gps=1368983715
    f0,n=100.,11/3
    s=dict(f0=f0,n=n,kn=1/((n-1)*f0**(n-1)*100),
           tstart=gps,pepoch=tc.gps2mjd(gps))
    validate_heterodyne_window(s,99.)
    np.testing.assert_raises(HeterodyneCoalescenceError,validate_heterodyne_window,s,101.)
    # The actual reference epoch, not the midpoint or nominal duration,
    # determines the coalescence time in this clock.
    validate_heterodyne_window(dict(s,pepoch=tc.gps2mjd(gps+20)),105.)


def test_band_limited_window():
    gps=1368983715
    f0,n,tcoal=100.,11/3,100.
    s=dict(f0=f0,n=n,kn=1/((n-1)*f0**(n-1)*tcoal),
           tstart=gps,pepoch=tc.gps2mjd(gps),maxf=169.)
    tfft=1.
    # Same fixture in MATLAB; physical exit is at 75.3 seconds.
    duration=band_limited_duration(s,120.,tfft)
    assert duration==75.
    assert band_limited_duration(s,60.25,tfft)==60.25
    f=frequency_track(phase_time(s,gps+np.array([duration,duration+.5])),
                      f0,s["kn"],n)
    assert f[0]<=s["maxf"]<f[1]
    np.testing.assert_array_equal(complete_sft_mask(
        gps+np.array([-.5,0,74,74.5,75,75.5]),gps,duration,tfft),
        [False,True,True,False,False,False])
    # Actual epoch (not midpoint), and no complete SFT.
    shifted=dict(s,pepoch=tc.gps2mjd(gps+20))
    assert band_limited_duration(shifted,120.,tfft)==95.
    np.testing.assert_raises(HeterodyneWindowError,band_limited_duration,
        dict(s,pepoch=tc.gps2mjd(gps-75)),120.,tfft)


if __name__ == "__main__":
    test_frequency_boundary()
    test_planned_window()
    test_band_limited_window()
    print("PASS heterodyne frequency boundary and actual reference epoch")

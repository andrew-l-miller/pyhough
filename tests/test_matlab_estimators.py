"""Numerical regression cases for USE_reestimate_pow_spec and hfdf_peak."""
import numpy as np
from pyhough import FFTing, cand_sel


def test_ar_direction_and_normalization():
    # w=1/2. These values are derived from the MATLAB recurrence.
    x = np.sqrt([1.,4.,2.]).astype(complex)
    for direction, power in ((0,[2.,4.,2.]),(1,[1.5,2.5,31/14])):
        asd = FFTing.USE_reestimate_pow_spec(x,np.log(2),2.,3.,
                                             twoway_flag=direction)
        np.testing.assert_allclose(asd**2,72*np.array(power),rtol=1e-14)


def test_ar_extreme_spike_and_restart():
    # The isolated bin is vetoed in both directions.
    asd = FFTing.USE_reestimate_pow_spec([1.,10.,1.],np.log(2),1/np.sqrt(2),1.)
    np.testing.assert_allclose(asd,1.)
    # Exact rational values from the original 1-based update equations,
    # including the rewind after maxage consecutive high ratios.
    x = np.sqrt([1.,100.,100.,100.,1.])
    for direction, power in (
        (0,[45,2803/31,401/5,403/7,100]),
        (1,[145/2,11177/155,12233/155,513/7,18371/254]),
    ):
        asd = FFTing.USE_reestimate_pow_spec(x,np.log(2),1/np.sqrt(2),1.,
                                             twoway_flag=direction,maxage=1)
        np.testing.assert_allclose(asd**2,power,rtol=1e-14)


def test_ar_constant_and_zero_fft():
    for value in (0.,2e-22):
        x = np.full(100,value*(1+1j))
        result = FFTing.USE_reestimate_pow_spec(x,.25,.3,.7)
        np.testing.assert_allclose(result,np.full(100,2*value*.3*.7),rtol=1e-14,atol=0.)


def test_fh_peak_primary_and_secondary():
    f = 100.+np.arange(32)*.25
    sd = np.array([-1e-6,0.,1e-6])
    baseline = np.resize(np.arange(8.,13.),len(f))
    hmap = np.vstack([baseline-1,baseline,baseline-2])
    # The crop excludes both endpoints. Secondary is 10 bins away,
    # greater than 2*mno=8 at frenh=1.
    hmap[0,3] = 40
    hmap[2,13] = 25
    hmap[0,0] = 1000
    hmap[2,-1] = 1000
    result,info,check = cand_sel.hfdf_peak(hmap,f,sd,1,minf=f[1],maxf=f[-2],
                                           patch=[1,2,.3,.4,.8])
    np.testing.assert_array_equal(result[0],f[[3,13]])
    np.testing.assert_array_equal(result[3],sd[[0,2]])
    np.testing.assert_array_equal(result[4],[40,25])
    np.testing.assert_array_equal(result[8],[1,2])
    np.testing.assert_allclose(result[1:3],[[1,1],[2,2]])
    np.testing.assert_allclose(result[6:8],[[.15,.15],[.1,.1]])
    maxima = hmap[:,1:-1].max(axis=0)
    median = np.median(maxima)
    sigma = np.median(abs(maxima-median))/.6745
    np.testing.assert_allclose(result[5],(np.array([40,25])-median)/sigma)
    np.testing.assert_array_equal(check["ix"],[0,30])
    assert info["ncand"] == 2
    primary,_,_ = cand_sel.hfdf_peak(hmap,f,sd,1,minf=f[1],maxf=f[-2],peak_mode=1,patch=[1,2,.3,.4,.8])
    np.testing.assert_array_equal(primary,result[:,:1])


def test_fh_peak_zero_mad_is_not_infinite_significance():
    f = np.arange(12.)
    sd = np.array([0.])
    hmap = np.full((1,len(f)),10.)
    hmap[0,5] = 50.
    c,_,_ = cand_sel.hfdf_peak(hmap,f,sd,1)
    assert c.shape == (9,1)
    assert c[0,0] == 5
    assert np.isnan(c[5,0])

"""Fixed values protect the numerical output independently of recovery cuts."""
from types import SimpleNamespace
import numpy as np
from pyhough import FFTing, cand_sel, inject, pm


def test_chirping_strain_complex_fourier_bins():
    t = np.arange(256)/64.
    sft = inject.inject_into_sft(t,13.125-.04*t,1.6e-23,np.zeros(256,complex),1.)
    expected = np.array([.680367258177+.188935186120j,2.379834645346+3.012641360244j,
                         -.240015740966-.898976533646j,-.253266889572-.313388819053j])
    np.testing.assert_allclose(sft[51:55]/1e-21,expected,rtol=1e-9,atol=0.)


def _master():
    rng = np.random.Generator(np.random.PCG64(731))
    return np.fft.rfft(rng.standard_normal(512*128)*1e-22)[:-1]


def test_ar_psd_physical_units():
    master = _master()
    asd = FFTing.USE_reestimate_pow_spec(master,1/128,np.sqrt(1/(512*65536)),1.)
    # Scale by 1e-47 strain^2/Hz so tiny physical quantities cannot pass
    # accidentally because of an absolute tolerance near 1e-8.
    np.testing.assert_allclose(asd[[9000,12000,16000,20000]]**2/1e-47,
        [3.70684780,3.86275183,3.73783683,3.88821558],rtol=1e-8,atol=0.)


def test_long_psd_and_equalized_power():
    head = SimpleNamespace(tsamplu=1/512,tbase=128.,red=1,normw=1.,gps_sec=1370000000)
    ts,f,_,sps,power = FFTing.change_fft_length_longpsd(
        _master(),head,.5,64.,160.,band=True,L=4.,K=8,mode="ar")
    assert power.shape == (48,256)
    # Include both ends, an interior reference change and the padded FFT.
    sample = ([5,15,34,45],[0,20,111,255])
    physical_psd = sps[sample]**2*head.tsamplu/256
    np.testing.assert_allclose(physical_psd/1e-47,
        [4.26032017952,3.32414471454,3.70910339356,1.86578233633],rtol=1e-8,atol=0.)
    np.testing.assert_allclose(power[sample],
        [1.81191287502,.80626298868,.26949329307,.09656001901],rtol=1e-8,atol=0.)
    pt,pf,_,index = pm.make_peakmap_from_spectrogram(np.array(ts),f,power,2.5)
    assert len(pt) == 979
    np.testing.assert_array_equal(index[:6],[0,3,4,9,12,16])
    np.testing.assert_array_equal(pf[:5],[76.,98.,148.,100.,94.])


def test_2d_log_grid_crop_and_suppression():
    freq = np.arange(100.,112.)
    job = dict(n=1.,gridx=np.log(freq),gridk=np.arange(5.)*1e-5,
               dx=.01,df=1.,minf=101.,maxf=110.,epoch=60000.,dur=2000.)
    cr = np.zeros((5,12))
    cr[1,0],cr[2,3],cr[3,4],cr[2,8] = 100.,12.,11.,9.
    c,meta = cand_sel.select_cands_2d(cr,job,2,candidates_per_patch=4,min_sep=2)
    assert meta["ncand"] == 2
    np.testing.assert_array_equal(c[5],[12.,9.])
    np.testing.assert_allclose(c[13],[103.,108.],rtol=1e-12,atol=0.)
    np.testing.assert_allclose(c[3],[2e-5,2e-5],rtol=1e-12,atol=0.)

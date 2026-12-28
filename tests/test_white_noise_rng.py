"""Optional generator and band crop preserve the short-FFT normalization."""
import numpy as np
from pyhough.FFTing import sub_whitenoise


def test_white_noise_rng_and_crop():
    z,asd=sub_whitenoise(2048,.01,1.,rng=np.random.default_rng(2))
    w,b=sub_whitenoise(2048,.01,1.,rng=np.random.default_rng(2),band=slice(10,110))
    np.testing.assert_array_equal(w,z[10:110])
    np.testing.assert_allclose(b,np.median(abs(w))*.01*np.sqrt(2/np.log(2)))
    assert abs(np.mean(2*abs(z)**2*.01**2/asd**2)-1)<.1

"""Analytical checks of strain scale, peak probabilities and long PSD."""
from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad
from scipy.stats import ncx2

from pyhough import FFTing, hm, inject, pm


def test_strain_amplitude_predicts_number_count_and_cr(request, summary_calibration):
    # Independent rectangular, on-bin SFTs with a unit detector response
    # and known one-sided noise ASD. No empirical PSD or candidate selection
    # enters this calibration, so the analytical answer is independent.
    rng = np.random.default_rng(2026)
    N, T, n_sfts = 64, 4., 12000
    dt = T/(2*N)
    asd, h0 = 1.12e-23, 1.0e-23
    norm = np.sqrt(2*dt/(2*N))
    noise_power = (asd/norm)**2
    t = np.arange(N)*2*dt
    tone = h0*np.exp(2j*np.pi*7*t/T)
    exact_fft = inject.inject_sig_into_sft(tone,np.zeros(N,complex),1.)
    np.testing.assert_allclose(abs(exact_fft[7]), N*h0, rtol=1e-12, atol=0.)
    assert np.max(abs(np.delete(exact_fft,7))) < 1e-12*N*h0

    noise = np.sqrt(noise_power/2)*(rng.normal(size=(n_sfts,N))+
                                     1j*rng.normal(size=(n_sfts,N)))
    out = inject.inject_sig_into_sft(tone,noise,1.)
    power = abs(out)**2/noise_power
    times = np.arange(n_sfts)*T
    freqs = np.arange(N)/T
    pt,pf,_,_ = pm.make_peakmap_from_spectrogram(times,freqs,power.T,2.5)
    counts = hm.hfdf_hough_fast(pt,pf,T,np.array([0.]),0.)
    pixel = int(round((freqs[7]-pf.min())*T))
    count = counts[0,pixel]
    assert np.argmax(counts[0]) == pixel
    assert count == sum(1 in pm.select_local_max(row[6:9],2.5) for row in power)

    # 2*power in the signal bin is noncentral chi-squared with 2 dof.
    # Both neighboring bins must be lower as well as the threshold passed.
    lam = 2*(N*h0)**2/noise_power
    p1 = quad(lambda r: 2*ncx2.pdf(2*r,2,lam)*(-np.expm1(-r))**2,
              2.5,np.inf)[0]
    q = np.exp(-2.5)
    p0 = q-q**2+q**3/3
    mu = n_sfts*p0
    sigma = np.sqrt(n_sfts*p0*(1-p0))
    expected_cr = (n_sfts*p1-mu)/sigma
    predicted_scatter = np.sqrt(n_sfts*p1*(1-p1))/sigma
    cr = (count-mu)/sigma
    lines = [
        f"h0={h0:.2e}, ASD={asd:.2e}, TFFT={T:g} s, N={n_sfts}",
        f"Expected count={n_sfts*p1:.2f} | measured={count:g}",
        f"Expected CR={expected_cr:.3f} +/- {predicted_scatter:.3f} | measured={cr:.3f}",
    ]
    request.node.user_properties.append(("scientific_report", "\n  ".join(lines)))
    print("\n".join(lines))
    summary_calibration("known PSD strain", n_sfts*p1, count, expected_cr, cr, distribution="Binomial")
    assert abs(cr-expected_cr) < 5*predicted_scatter


def test_long_psd_noise_normalization():
    # Gaussian master in the units of a native positive-frequency FFT.
    rng = np.random.default_rng(731)
    dt, native, tfft = 1/512.,256.,.5
    n = int(native/dt)
    master = np.fft.rfft(rng.normal(size=n))[:-1]
    head = SimpleNamespace(tsamplu=dt,tbase=native,red=1,normw=1.,
                           gps_sec=1370000000)
    ts,fr,_,_,power = FFTing.change_fft_length_longpsd(
        master,head,tfft,71.,169.,band=True,L=4.,K=8)
    values = power[:,:-1].ravel()  # exclude last zero-padded short FFT
    assert len(ts) == power.shape[1]
    assert abs(values.mean()-1) < .10
    assert abs(values.std()-1) < .15
    assert abs(np.mean(values>2.5)-np.exp(-2.5)) < .02


def test_long_psd_reference_excludes_target_samples():
    # Changing the target FFT's noise cannot modify its long PSD estimate.
    rng = np.random.default_rng(14)
    x = rng.normal(size=8192)
    y = x.copy()
    y[:128] *= 100
    for mode in ("raw","ar","median"):
        a = next(FFTing._long_psd(x,1/256.,128,3,4.,8,mode))
        b = next(FFTing._long_psd(y,1/256.,128,3,4.,8,mode))
        np.testing.assert_array_equal(a,b)


def test_off_bin_peak_count_and_cr(summary_calibration):
    # Exact rectangular-window response, including leakage into both neighbors.
    rng = np.random.default_rng(2027)
    n, trials, amplitude = 64, 20000, 0.20
    t = np.arange(n)/n
    q = np.exp(-2.5)
    p0 = q-q*q+q**3/3
    for offset in (0., .125, .25, .375, .5):
        tone = amplitude*np.exp(2j*np.pi*(7+offset)*t)
        signal = np.fft.fft(tone)/np.sqrt(n)
        noise = (rng.normal(size=(trials,n))+1j*rng.normal(size=(trials,n)))/np.sqrt(2)
        power = abs(noise+signal)**2
        lam = 2*abs(signal[6:9])**2
        p1 = quad(lambda r: 2*ncx2.pdf(2*r,2,lam[1]) *
                  ncx2.cdf(2*r,2,lam[0])*ncx2.cdf(2*r,2,lam[2]),2.5,np.inf)[0]
        count = np.count_nonzero((power[:,7]>2.5)&(power[:,7]>power[:,6])&(power[:,7]>power[:,8]))
        sigma = np.sqrt(trials*p0*(1-p0))
        print(f"offset={offset:g}: count={count}, expected={trials*p1:.3f}, CR={(count-trials*p0)/sigma:.3f}, expected CR={trials*(p1-p0)/sigma:.3f}")
        summary_calibration(f"known PSD offset {offset:g}", trials*p1, count,
                            trials*(p1-p0)/sigma, (count-trials*p0)/sigma,
                            distribution="Binomial")
        assert abs(count-trials*p1)<5*np.sqrt(trials*p1*(1-p1))


def test_overlapping_fft_peak_count_covariance():
    # Independent realizations; compare variance of sums with lag covariance.
    rng = np.random.default_rng(2028)
    n, segments, trials = 64, 32, 8000
    x = (rng.normal(size=(trials,n+(segments-1)*n//2))+1j*rng.normal(size=(trials,n+(segments-1)*n//2)))/np.sqrt(2)
    votes = []
    for j in range(segments):
        p = abs(np.fft.fft(x[:,j*n//2:j*n//2+n],axis=1)/np.sqrt(n))**2
        votes.append((p[:,7]>2.5)&(p[:,7]>p[:,6])&(p[:,7]>p[:,8]))
    votes = np.asarray(votes,dtype=float).T
    # Estimate covariance on one ensemble, validate on an independent half.
    train, validation = np.split(votes,2)
    p = train.mean()
    cov = np.mean((train[:,:-1]-p)*(train[:,1:]-p))
    predicted = segments*p*(1-p)+2*(segments-1)*cov
    measured = validation.sum(axis=1).var(ddof=1)
    print(f"independent variance={segments*p*(1-p):.4f}, covariance corrected={predicted:.4f}, measured={measured:.4f}")
    assert abs(measured/predicted-1)<.12

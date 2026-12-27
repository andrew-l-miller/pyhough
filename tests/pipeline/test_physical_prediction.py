"""One injection per case; independent vote counting and known-PSD approximation.

The probability calculation uses the injected Fourier signal and known input Gaussian
noise power, not repeated Hough searches. Median/LongPSD and window-induced
correlations are not modeled: probability results are diagnostic, not gates.
"""
import json
import numpy as np
import pytest
from scipy.special import roots_legendre
from scipy.stats import ncx2
import test_pipeline as pipeline

antenna = pipeline.antenna
CASES = ["mono", "fdot", "doppler", "heterodyne", "n1", "n3", "n5", "n7", "0PN", "3.5PN"]
NODES, WEIGHTS = roots_legendre(96)


def peak_probability(lam):
    """Independent neighboring powers, normalized by true noise power."""
    upper = np.maximum(80., lam[:, 1] + 20*np.sqrt(4+4*lam[:, 1]))
    lower = 2*pipeline.THRESHOLD
    x = lower + (upper[:, None]-lower)*(NODES+1)/2
    integrand = (ncx2.pdf(x, 2, lam[:, 1, None]) *
                 ncx2.cdf(x, 2, lam[:, 0, None]) *
                 ncx2.cdf(x, 2, lam[:, 2, None]))
    return (upper-lower)/2 * (integrand @ WEIGHTS)


@pytest.mark.parametrize("case", CASES)
def test_physical_count_prediction(case, tmp_path, antenna, request, monkeypatch):
    # Scope synthetic mode to this test; ordinary recovery tests are unchanged.
    monkeypatch.setenv("PYHOUGH_SFDB_DIR", "synthetic")
    captured, timed, corrected = [], {}, []
    original_inject = pipeline.inject.inject_sig_into_sft
    original_into = pipeline.inject.inject_into_sft
    original_short = pipeline.FFTing.change_FFT_length
    original_het = pipeline.FFTing.heterodyne_from_sft

    def record(signal, noise):
        # Full native SFTs (including the band-limited Doppler branch) retain
        # the master FFT normalization. Shortened SFTs are handled below.
        tfft = 8. if case == "heterodyne" else pipeline.CW_TFFT
        variance = pipeline.ASD**2 * tfft * pipeline.FS**2 / 2
        captured.append((np.asarray(signal).copy(), variance))

    def inject_signal(sig, noise, norm):
        record(np.fft.fft(sig)*norm, noise)
        return original_inject(sig, noise, norm)

    def inject_frequency(t, f, amp, noise, norm):
        phase = pipeline.inject.phase_from_frequency(t, f)
        record(np.fft.fft(amp*np.exp(1j*phase))*norm, noise)
        return original_into(t, f, amp, noise, norm)

    def shorten(*args, **kwargs):
        start = len(captured)
        result = original_short(*args, **kwargs)
        times, freqs, ffts, _, _ = result
        new = captured[start:]
        # Fixtures use nonzero Gaussian master FFTs, hence one injection per column.
        assert len(new) == len(times)
        indices = np.rint(freqs/ (freqs[1]-freqs[0])).astype(int)
        # Propagate the known master Fourier variance through the inverse
        # FFT, window, zero padding and sqrt(2) one-sided FFT convention.
        master, header, tfft = args[:3]
        dt = header.tsamplu
        nmaster = 2*len(master)
        nfft = int(tfft/dt)
        master_variance = pipeline.ASD**2/(2*header.normd**2*header.normw**2)
        window = pipeline.FFTing.pswindow(kwargs.get("win", 3), nfft)
        central_length = 2*(nmaster//4)
        for i, (t, (signal, _)) in enumerate(zip(times, new)):
            live = min(nfft, central_length-i*(nfft//2))
            weights = window.copy()
            weights[max(0, live):] = 0.
            # The reconstructed master has a zero Nyquist coefficient.
            # Subtract its missing contribution to each marginal variance.
            nyquist = np.fft.fft(weights*(-1.)**np.arange(nfft))
            variance = (2*master_variance/nmaster *
                        (np.sum(weights**2)-abs(nyquist[indices])**2/nmaster))
            timed[float(t)] = (signal[indices], variance)
        del captured[start:]
        return result

    def heterodyne(sft, *args, **kwargs):
        result = original_het(sft, *args, **kwargs)
        # The fixture calls the transform on injected data and then noise.
        if len(corrected) < len(captured):
            signal, variance = captured[-1]
            corrected.append((original_het(signal, *args, **kwargs), variance))
        return result

    monkeypatch.setattr(pipeline.inject, "inject_sig_into_sft", inject_signal)
    monkeypatch.setattr(pipeline.inject, "inject_into_sft", inject_frequency)
    monkeypatch.setattr(pipeline.FFTing, "change_FFT_length", shorten)
    monkeypatch.setattr(pipeline.FFTing, "heterodyne_from_sft", heterodyne)

    def compare(data, mask, count, mu, sigma, h0, frequency, slope):
        ts, fr, power = data
        # Independent local-maximum selection and direct template votes.
        selected = np.zeros_like(power, dtype=bool)
        selected[1:-1] = ((power[1:-1] > pipeline.THRESHOLD) &
                          (power[1:-1] > power[:-2]) & (power[1:-1] > power[2:]))
        direct = int(np.sum(selected & mask))
        mask[[0, -1]] = False
        if timed:
            records = [timed[min(timed, key=lambda x: abs(x-t))] for t in ts]
            assert all(abs(min(timed, key=lambda x: abs(x-t))-t) < 1e-3 for t in ts)
        else:
            records = corrected if case == "heterodyne" else captured
            assert len(records) == len(ts)
            # Native Doppler injection is already band-limited; other full SFTs are not.
            if case != "doppler":
                indices = np.rint(fr/(fr[1]-fr[0])).astype(int)
                records = [(signal[indices], variance) for signal, variance in records]
        signal = np.column_stack([r[0] for r in records])
        variance = np.column_stack([np.broadcast_to(r[1], r[0].shape) for r in records])
        assert signal.shape == power.shape and np.all(variance > 0)
        lam = 2*abs(signal)**2/variance
        bins, columns = np.nonzero(mask)
        probs = peak_probability(np.column_stack([lam[bins+j, columns] for j in (-1,0,1)]))
        mean = float(probs.sum())
        sd = float(np.sqrt(np.sum(probs*(1-probs))))
        expected_cr = (mean-mu)/sigma
        observed_cr = (count-mu)/sigma
        z = (count-mean)/sd if sd > 0 else float('nan')
        result = dict(case=case, h0=float(h0), trials=1, expected_count=mean,
                      measured_count=float(count), direct_count=direct, count_sd=sd,
                      expected_cr=float(expected_cr), measured_cr=float(observed_cr),
                      cr_sd=float(sd/sigma), predictive_z=float(z), frequency=float(frequency),
                      slope=float(slope), passed=bool(direct==count),
                      method="Independent-bin noncentral chi-square; known synthetic input PSD",
                      input_psd=float(pipeline.ASD**2),
                      noise_power_median=float(np.median(variance[bins, columns])),
                      lambda_median=float(np.median(lam[bins, columns])),
                      distribution="Independent Bernoulli approximation; correlations omitted",
                      analytical_status="Diagnostic only: median/LongPSD and correlations not modeled")
        request.node.user_properties.append(("physical_prediction", result))
        print(json.dumps(result, indent=2))
        assert direct == count, result

    def fh(request, data, duration, tfft, f0, fdot, h0, vs, title, description):
        bg = {}
        _, counts, fs, grid, _ = pipeline.fh_search(data, duration, vs, tfft, diagnostics=bg)
        ix = np.argmin(abs(fs-(f0+fdot*duration/2)))
        ik = np.argmin(abs(grid-fdot))
        ts, fr, _ = data
        freq = fr[:, None] if vs is None else fr[:, None]/(1+vs[:,0])
        mask = np.rint((freq-fs[0])*tfft-grid[ik]*(ts-ts[0]-duration/2)*tfft)==ix
        compare(data, mask, counts[ik,ix], bg['mu'], bg['sigma'], h0, fs[ix], grid[ik])
        best = np.zeros(17)
        best[3] = grid[ik]
        return best

    def gfh(request, data, tfft, duration, n, k, f0, gridk, h0, title, mc=None, expected_f=None):
        _, counts, info, mu, sigma = pipeline.gfh_search(data,tfft,n,gridk,duration)
        if expected_f is None:
            x = pipeline.physics.shift_x0_by_time(pipeline.physics.get_x0_from_f0(f0,n), k, duration/2,n)
        else:
            x = pipeline.physics.get_x0_from_f0(expected_f,n)
        ix = int(np.clip(np.searchsorted(info['gridx'],x,side='right')-1,0,len(info['gridx'])-1))
        ik = np.argmin(abs(gridk-k))
        ts, fr, _ = data
        epoch = pipeline.time_conversions.gps2mjd(ts[0]+duration/2)
        elapsed = 86400*(np.asarray([pipeline.time_conversions.gps2mjd(t) for t in ts])-epoch)
        transformed = np.log(fr) if n==1 else fr**(1-n)
        slope = gridk[ik]*(1 if n==1 else n-1)*(1 if n in (3,5,7) else -1)
        x0 = transformed[:,None]-slope*elapsed
        edges = np.r_[info['gridx'], info['gridx'][-1]+info['dx'][-1]]
        if n==1:
            edges = np.nextafter(np.nextafter(edges,-np.inf),-np.inf)
        mask = (x0>=edges[ix]) & (x0<edges[ix+1])
        compare(data,mask,counts[ik,ix],mu[ik,ix],sigma[ik,ix],h0,
                pipeline.physics.get_f0_from_x0(info['gridx'][ix],n),gridk[ik])

    monkeypatch.setattr(pipeline, 'fh_recovery', fh)
    monkeypatch.setattr(pipeline, 'gfh_recovery', gfh)
    monkeypatch.setattr(pipeline, 'note', lambda *args: None)
    gps, local_psd, _ = pipeline.local_template()
    paths = pipeline.search_files() if case in ("doppler", "0PN", "3.5PN") else []
    mode = "local" if paths else "synthetic"
    if case == "doppler" and not paths:
        path, _ = pipeline.write_sfdb(tmp_path/"native.SFDB09", gps, 64., 8192., None, 43)
        paths = [path]
    if case in ("0PN", "3.5PN") and not paths:
        path, _ = pipeline.write_sfdb(tmp_path/"binary.SFDB09", gps, 1024., 314., None, 42)
        paths = [path]


    if case in ("mono", "fdot"):
        path, _ = pipeline.write_sfdb(tmp_path/"cw.SFDB09", gps, pipeline.CW_TFFT,
            pipeline.CW_DUR, local_psd, 43)
        pipeline.cw_search(case,path,antenna,request)
    elif case.startswith("n"):
        path, _ = pipeline.write_sfdb(tmp_path/"transient.SFDB09", gps, 8., 2000., None, 42)
        pipeline.neutron_star_search(float(case[1:]),path,antenna,request)
    elif case == "doppler":
        pipeline.native_cw(paths,antenna,request,mode)
    elif case == "heterodyne":
        pipeline.test_heterodyne_fh(tmp_path,antenna,request)
    else:
        pipeline.binary_search(paths,mode,case=="3.5PN",antenna,request)

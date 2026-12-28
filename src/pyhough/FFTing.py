
import numpy as np
from scipy.signal import medfilt
from numba import njit
import matplotlib.pyplot as plt
from pyhough import inject
from pyhough import time_conversions

def heterodyne_from_sft(
    sft,
    sour_to_het,
    dtori,
    mjd,
    lfftori,
    gps0,
    new_gps_sec,
    num_orig_FFT=0,
    tfft_orig=0.0,
):
    """
    Heterodyne an SFT using a source/provider describing the signal
    to be removed.

    Parameters
    ----------
    sour_to_het : Injection or provider
        Source model used to compute the heterodyne phase evolution.
    """

    tt = (
        dtori * np.arange(lfftori)
        + (new_gps_sec - gps0)
        + num_orig_FFT * tfft_orig / 2
        + time_conversions.tdt2tdb(mjd)
    )

    if hasattr(sour_to_het, "ctx"):
        # Injection object
        _, fsss = sour_to_het(tt, num_orig_FFT)
        provider = sour_to_het.provider
    else:
        # Bare provider
        _, fsss = sour_to_het(tt, num_orig_FFT, None)
        provider = sour_to_het

    provider_params = getattr(provider, "params", {})
    f0_ref = provider_params.get("f0", fsss[0])

    # MATLAB:
    # ph1=mod(cumsum(fsss-simsour.f0).*[0 diff(tt)],1)*2*pi;

    dt_step = np.concatenate(([0.0], np.diff(tt)))
    phase = np.mod(np.cumsum((fsss - f0_ref) * dt_step), 1.0) * 2 * np.pi

    correction = np.exp(-1j * phase)

    return np.fft.fft(np.fft.ifft(sft) * correction)

def pswindow(typ, length, par=None):
    """
    Computes windows for power spectrum estimates.
    
    Args:
        typ : int or str
            Window type:
            0 or 'no'       : no window (flat)
            1 or 'bartlett' : Bartlett window
            2 or 'hanning'  : Hanning window
            3 or 'flatcos'  : flat-top with cosine edge
            4 or 'tukey'    : Tukey window
            5 or 'gauss'    : Gaussian (3 sigma)
        length : int
            Length of the window
        par : float, optional
            Parameter for Tukey window (alpha)
    
    Returns:
        y : np.ndarray
            Window array of shape (length,)
    """
    y = np.ones(length)
    len4 = int(np.ceil(length / 4))

    # Map numeric types to strings
    if isinstance(typ, (int, float)):
        if typ == 1:
            typ = 'bartlett'
        elif typ == 2:
            typ = 'hanning'
        elif typ == 3:
            typ = 'flatcos'
        elif typ == 4:
            typ = 'tukey'
        elif typ == 5:
            typ = 'gauss'
        else:
            typ = 'no'

    typ = str(typ).lower()

    if typ in ('bartlett', 'hanning'):
        # Preserve the original even-length windows and normalization.
        # For odd lengths there is one central maximum, not two.
        if length <= 1:
            return y
        half = (length + 1) // 2
        ramp = np.minimum(np.arange(1, length + 1),
                          np.arange(length, 0, -1))
        if typ == 'bartlett':
            y = (ramp / half) * np.sqrt(3)
        else:
            y = (1 - np.cos(ramp * np.pi / half)) * np.sqrt(2/3)

    elif typ == 'flatcos':
        y[:len4] = (1 - np.cos(np.arange(1, len4+1) * np.pi / len4)) / 2
        y[-len4:] = y[:len4][::-1]
        y *= np.sqrt(length / np.sum(y**2))

    elif typ == 'tukey':
        if par is None:
            par = 0.5  # default alpha if not provided
        lenx = int(round(par * length / 2))
        y[:lenx] = (1 - np.cos(np.arange(1, lenx+1) * np.pi / lenx)) / 2
        y[-lenx:] = y[:lenx][::-1]
        y *= np.sqrt(length / np.sum(y**2))

    elif typ == 'gauss':
        dx = 6 / (length - 1)
        x = np.arange(-3, 3 + dx, dx)
        y = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
        y *= np.sqrt(length / np.sum(y**2))

    elif typ == 'no':
        y = np.ones(length)

    else:
        raise ValueError(f"Unknown window type: {typ}")

    return y


def get_original_strains(sft):
    opposite = np.flipud(sft)

    appending2 = np.hstack((0, np.conj(opposite[0:-1])))

    old_sft = np.hstack((sft, appending2))

    strains=np.fft.ifft(old_sft)
    
    return strains

@njit
def _reestimate_ar_power(x, w, maxage, twoway_flag):
    """Directional recursions and restart rules from USE_reestimate_pow_spec."""
    N = len(x)
    maxdin = 2.5
    xamed = np.zeros(N)
    xamed[-1] = x[-1]
    age, k, w_norm, xw = 0, N-2, 0., 0.
    kinizio = 0
    # Reverse sweep: the last bin is the initial reference, but is not
    # included in the first weighted update (as in the MATLAB routine).
    while k >= 0:
        ratio = x[k]/xamed[k+1] if xamed[k+1] != 0 else 1.
        if ratio <= maxdin:
            age = 0
            xw = x[k]+w*xw
            w_norm = 1+w*w_norm
            xamed[k] = xw/w_norm
        else:
            if age == 0:
                kinizio = k
            age += 1
            ad = x[kinizio+1] if ratio >= 10*maxdin else x[k]
            xw = ad+w*xw
            w_norm = 1+w*w_norm
            xamed[k] = xamed[k+1]
        if age <= maxage:
            k -= 1
        else:
            k = min(k+age-1, N-1)
            if k < N-1:
                xamed[k+1] = x[k]
            age = 0

    if not twoway_flag:
        return xamed
    high_to_low = xamed.copy()
    age, k, w_norm, xw = 0, 0, 0., 0.
    xamed[0] = x[0]
    # Forward sweep: both boundary bins use ratio=1, unlike the reverse
    # initialization. Keep that asymmetry for MATLAB compatibility.
    while k < N:
        ratio = (x[k]/xamed[k-1]
                 if 0 < k < N-1 and xamed[k-1] != 0 else 1.)
        if ratio <= maxdin:
            age = 0
            xw = x[k]+w*xw
            w_norm = 1+w*w_norm
            xamed[k] = xw/w_norm
        else:
            if age == 0:
                kinizio = k
            age += 1
            ad = x[kinizio-1] if ratio >= 10*maxdin else x[k]
            xw = ad+w*xw
            w_norm = 1+w*w_norm
            xamed[k] = xamed[k-1]
        if age <= maxage:
            k += 1
        else:
            k = max(k-age+1, 0)
            if k > 0:
                xamed[k-1] = x[k]
            age = 0
    return (high_to_low+xamed)/2


def USE_reestimate_pow_spec(new_sft, df, normd, normw,
                            twoway_flag=1, tau=1., maxage=10):
    """Estimate one-sided ASD using the supplied MATLAB AR algorithm.

    tau is the frequency memory in Hz; w=exp(-df/tau). Freeze the estimate
    above power ratio 2.5, replace extreme updates (ratio >=25), and rewind
    after maxage bins. The two directional power estimates are averaged
    before taking the square root. Output is sqrt(power)*normd*normw*sqrt(2).

    Unlike the MATLAB default-variable typo, an explicit twoway_flag=0
    actually selects the high-to-low sweep only.
    """
    sft = np.asarray(new_sft, dtype=np.complex128)
    if sft.ndim != 1 or not sft.size or not np.all(np.isfinite(sft)):
        raise ValueError("new_sft must be a nonempty finite 1D FFT")
    if not np.all(np.isfinite([df, normd, normw, tau])) or min(df,normd,normw,tau) <= 0:
        raise ValueError("df, normd, normw and tau must be finite and positive")
    if twoway_flag not in (0,1) or maxage < 0 or int(maxage) != maxage:
        raise ValueError("twoway_flag must be 0 or 1 and maxage a nonnegative integer")
    power = _reestimate_ar_power(abs(sft)**2, np.exp(-df/tau),
                                 int(maxage), bool(twoway_flag))
    return np.sqrt(power)*normd*normw*np.sqrt(2.)


# Python-style spelling of the same function.
use_reestimate_pow_spec = USE_reestimate_pow_spec


def running_median_asd(sft, normd=2.0**(-0.5), normw=1., window=21):
    """Running-median ASD in the existing PyHough normalization convention."""
    return np.sqrt(medfilt(np.abs(sft)**2, kernel_size=window) / np.log(2)) * normd * normw * np.sqrt(2.)


def _long_psd(strains, dt, nfft, win, L, K, mode):
    """Projected noise powers in the internal sqrt(2)*FFT convention."""
    M = int(round(L/dt))
    if M % nfft or M % 2 or K < 1 or int(K) != K:
        raise ValueError("Require integer long/short FFT ratio and positive integer K")
    ws, wl = pswindow(win, nfft), pswindow(win, M)
    starts, powers = [], []
    for b in range(0, len(strains)-M+1, M):
        y = strains[b:b+M]
        if not np.all(np.isfinite(y)) or not np.any(y):
            continue
        z = np.fft.fft(y*wl)[:M//2]
        if mode == "ar":
            p = USE_reestimate_pow_spec(z, 1./L, 1/np.sqrt(2.), 1.)**2
        elif mode == "median":
            p = running_median_asd(z)**2
        else:
            p = abs(z)**2
        starts.append(b)
        powers.append(p)
    starts, powers = np.asarray(starts), np.asarray(powers)
    if len(starts) < 2:
        raise ValueError("Need at least two live complete long PSD blocks")
    scale = np.mean(ws**2)/np.mean(wl**2)
    bins = np.arange(nfft//2)*(M//nfft)
    G = np.fft.fft(abs(np.fft.fft(ws, M))**2/(M*np.sum(ws**2)))
    last, result = None, None
    for t in range(0, len(strains), nfft//2):
        nreal = min(nfft, len(strains)-t)
        valid = np.flatnonzero((starts+M <= t) | (starts >= t+nreal))
        if not len(valid):
            raise ValueError("No disjoint reference PSD blocks")
        order = np.argsort(abs(starts[valid]+M/2-t-nreal/2), kind="stable")
        use = tuple(sorted(valid[order[:K]]))
        if use != last or nreal < nfft:
            p = powers[list(use)].mean(axis=0)
            p = np.r_[p, p[-1], p[:0:-1]]
            kernel = G if nreal == nfft else np.fft.fft(
                abs(np.fft.fft(ws[:nreal], M))**2/(M*np.sum(ws**2)))
            # Convert the long-FFT power to units of the original short
            # sqrt(2)*FFT output. MATLAB returns physical ASD instead.
            q = (2*nfft/M)*scale*np.fft.ifft(np.fft.fft(p)*kernel).real[bins]
            if np.any(~np.isfinite(q)) or np.any(q <= 0):
                raise ValueError("Nonpositive projected PSD")
            result = np.sqrt(q)
            last = use
        yield result


def change_fft_length_longpsd(sft, sfdb_head, TFFT, minf, maxf,
                              L=4., K=8, mode="median", **kwargs):
    """Shorten FFTs with nearest disjoint long PSD blocks (MATLAB port).

    Return the same tuple and SPS units as change_FFT_length. Use a Gaussian
    master FFT and white_noise=False for a white-noise control. As in MATLAB,
    white_noise=True and TFFT other than 0.5 or 1 s bypass long PSD estimation.
    """
    if mode not in ("median", "ar", "raw"):
        raise ValueError("mode must be median, ar or raw")
    if kwargs.get("white_noise", False) or TFFT not in (.5, 1.):
        return change_FFT_length(sft, sfdb_head, TFFT, minf, maxf, **kwargs)
    if L not in (2., 3., 4.):
        raise ValueError("L must be 2, 3 or 4 seconds")
    return change_FFT_length(sft, sfdb_head, TFFT, minf, maxf,
                             long_psd=(L,K,mode), **kwargs)


def change_FFT_length(sft,sfdb_head,TFFT,minf,maxf,inj_provider=None,num_orig_FFT=0,downsamp=False,band=False,white_noise=False,win=3,sour_to_het=None,psd_method="median",long_psd=None):
    
    band = band or downsamp
    strains =  get_original_strains(sft)
    
    nsamps = len(strains)
    dt = sfdb_head.tsamplu
    tfft_orig = sfdb_head.tbase
    red = sfdb_head.red
    

    nfft = int(TFFT / dt)
    num1 = nsamps // 4
    num2 = 3 * num1
    strains_to_fft = strains[num1:num2]

    n1 = len(strains_to_fft)
    nover = nfft // 2

    df = 1.0 / TFFT
    Fs = 1.0 / dt
    w = pswindow(win, nfft)  
    freqs = np.arange(0, Fs/2, df)
    
    ind = 0
    SD = 86164.09053083288 #sidereal day
    nsid = 10000 #### hardcoded to match when sid1 and sid2 are made

    num_FFTs = int(np.ceil(2 * n1 / nfft))
    all_t0s = []

    if (2 * n1) % nfft == 0:
        cond2 = num_FFTs + 10000
    else:
        cond2 = num_FFTs - 2

    k1,k2,fr1,fr2,kss1,kss2,_,_ = get_sft_sps_and_f_inds(minf,maxf,nfft // 2,df,red,1)
    if band:
        nfftnew = k2 - k1
        num_samps = nfftnew
    else:
        num_samps = nfft // 2

    all_FFTs = np.zeros((num_FFTs,num_samps), dtype=complex)
    all_SPSs = np.zeros_like(all_FFTs, dtype=float)
    tf_map = np.zeros_like(all_FFTs, dtype=float)

    gps0 = sfdb_head.gps_sec
    sour = inj_provider.ctx.source if inj_provider is not None else None

    estimates = (_long_psd(strains_to_fft, dt, nfft, win, *long_psd)
                 if long_psd is not None and np.any(strains_to_fft) else None)
    for jj in range(num_FFTs):
        projected = next(estimates) if estimates is not None else None
        if ind == 0:
            x = strains_to_fft[:nfft]
        elif ind == num_FFTs - 1 or ind == cond2:
            x = strains_to_fft[ind*nover:]
            if (2*n1) % nfft == 0:
                x = np.concatenate((x, np.zeros(nfft//2)))
            else:
                x = np.concatenate((x, np.zeros(nfft - len(x))))
        else:
            x = strains_to_fft[ind*nover : ind*nover + nfft]

        x = x * w
        xx = np.fft.fft(x)
        full_sft = np.sqrt(2) * xx[:nfft//2] ### sqrt(2) is bilat to unilat parameter, coming from neglecting neg freqs
        new_gps_sec = gps0 + (1/2) * ind * TFFT
        # All-zero FFTs represent gaps or vetoed data. Preserve zero-filled
        # output columns; never synthesize noise or inject into these FFTs.
        if not np.any(full_sft):
            all_t0s.append(new_gps_sec)
            ind += 1
            continue

        mjd_time = time_conversions.gps2mjd(new_gps_sec)
        if white_noise:
            normd = np.sqrt(dt/nfft)
            normw = sfdb_head.normw
            full_sft,full_sps = sub_whitenoise(nfft // 2,normd,normw)
            norm_factor = normd * normw * np.sqrt(2) 
        elif projected is not None:
            full_sps = projected
        elif psd_method == "ar":
            full_sps = USE_reestimate_pow_spec(full_sft, df, 1/np.sqrt(2.), 1.)
        elif psd_method == "median":
            full_sps = running_median_asd(full_sft)
        else:
            raise ValueError("psd_method must be median or ar")

        if inj_provider is not None:
            if downsamp:
                dsfact,NORM = calc_dsfact(dt,minf,maxf)
                nsamp_orig = len(full_sft)
                dtnew,_  = get_downsampled_times_samps( dt,nsamp_orig,dsfact,full_sft[k1:k2] )
                inj_times = np.arange(nfftnew) * dtnew     
                st = time_conversions.gmst(mjd_time) + dtnew * (86400.0 / SD) * np.arange(nfftnew) / 3600.0

            else:
                NORM = 1.0  #### neeeds to be 1, because in sinusoid case, can recover amp h0 with np.max(np.abs((sig_f)) / len(sig_f)
                            #### 1 is consistent with how the inj_times are sampled in the non-downsampled case
                if not band:
                    k1 = 0
                    k2 = int(nfft /2)
                
                inj_times = np.arange(nfft / 2) * dt * 2 ### nfft/2 b/c nfft is including neg freq samples; analyt sig sampled at 2*dt           
                st = time_conversions.gmst(mjd_time) + dt * (86400.0 / SD) * np.arange(nfft / 2 ) / 3600.0
            
            tt = inj_times + (new_gps_sec - gps0) + num_orig_FFT * tfft_orig / 2 #+ time_conversions.tdt2tdb(mjd_time)

            amps, fsss = inj_provider(tt, num_orig_FFT)

            i1 = np.mod(np.floor(st * (nsid - 1) / 24.0 + 0.5).astype(int),nsid - 1)
            sid1 = inj_provider.ctx.sid1[i1]
            sid2 = inj_provider.ctx.sid2[i1]

            if downsamp:
                fsss = fsss - fr1
            
            phase_evol = inject.phase_from_frequency(tt,fsss)
            sig_t = amps * (sour.Hp() * sid1 + sour.Hc() * sid2) * np.exp(1j * phase_evol)
            if downsamp:
                full_sft = inject.inject_sig_into_sft(sig_t,full_sft[k1:k2],NORM)
            else:
                full_sft = inject.inject_sig_into_sft(sig_t,full_sft,NORM)
                full_sft = full_sft[k1:k2]

            full_sps = full_sps[k1:k2]
        else:
            if band:
                full_sft = full_sft[k1:k2]
                full_sps = full_sps[k1:k2]
            
        if sour_to_het is not None:
            full_sft = heterodyne_from_sft(
                full_sft,
                sour_to_het=sour_to_het,
                dtori=TFFT / len(full_sft),
                mjd=mjd_time,
                lfftori=len(full_sft),
                gps0=gps0,
                new_gps_sec=new_gps_sec,
                num_orig_FFT=num_orig_FFT,
                tfft_orig=tfft_orig,
            )
                
        all_FFTs[jj, :] = full_sft
        all_SPSs[jj, :] = full_sps
        noise_amp = full_sps / norm_factor if white_noise else full_sps
        tf_map[jj, :] = np.divide(
            np.abs(full_sft)**2, noise_amp**2,
            out=np.zeros_like(noise_amp, dtype=float),
            where=noise_amp > 0
        )

        all_t0s.append(new_gps_sec)
        ind += 1

    if band:
        freqs = freqs[k1:k2]
    return all_t0s,freqs,all_FFTs.T, all_SPSs.T, tf_map.T



def sub_whitenoise(lfft, normd,normw,ampnoise=7.94e-24, *, rng=None, band=None):
    """
    Generate complex white noise SFT (column vector style).

    Parameters
    ----------
    lfft : int
        FFT length
    ampnoise : float
        Noise amplitude scaling (expected one-sided ASD is sqrt(2)*ampnoise).
    normd, normw : float
        FFT normalization factors.
    rng : numpy.random.Generator, optional
        Independent reproducible random generator; default uses global RNG.
    band : slice, optional
        Crop the generated FFT before estimating its median ASD.

    Returns
    -------
    sft : ndarray, shape (lfft,)
        Complex white noise vector
    """

    scale = (
        (1.0 / normd) *
        (1.0 / normw) *
        ampnoise *
        (1.0 / np.sqrt(2.0))
    )

    draw = np.random.randn if rng is None else rng.standard_normal
    sft = (draw(lfft) + 1j * draw(lfft)) * scale
    if band is not None:
        sft = sft[band]

    median_abs = np.median(np.abs(sft))

    sps = (median_abs + np.zeros_like(sft,dtype='float')) \
          * normd \
          * normw \
          * np.sqrt(2.0)

    sps = sps * np.sqrt(1.0 / np.log(2.0))

    return sft,sps

import numpy as np


def calc_dsfact(dt, minf,maxf):
    """
    Compute downsampling factor and normalization.

    Parameters
    ----------
    dt : float
        Original time sampling interval.
    minf : array-like
    maxf : array-like
        min and max freqeuncies of the band to downsample to

    Returns
    -------
    dsfact : float
        Downsampling factor: dsfact = dt_new / dt_old
    NORM : float
        FFT normalization factor: NORM = 1/2 * dsfact
    """

    f_band_you_want = maxf - minf
    dt_prime = 1.0 / f_band_you_want
    dsfact = dt_prime / dt

    if dsfact > 1:
        # normalization for FFT because of downsampling
        # factor 2 due to complex vs real convention (PIA 12 Oct 2016)
        NORM = np.sqrt(dsfact * dsfact) / 2.0
        # equivalently: NORM = dsfact / 2.0
    else:
        NORM = 1.0 / 2.0

    return dsfact, NORM


def get_downsampled_times_samps(dtori,nsamples, dsfact, sft):
    """
    Compute new sampling time and FFT length after downsampling.

    Parameters
    ----------
    header : object or dict
        Must contain:
            - tsamplu   (original time sampling)
            - nsamples  (number of stored samples)
    dsfact : float
        Downsampling factor
    sft : array-like
        SFT data array

    Returns
    -------
    dtnew : float
        New sampling time
    lfftnew : int
        New FFT length
    """

    lfftori = nsamples * 2  # times 2 because extends to negative freqs

    if dsfact > 1:
        dtnew = dtori * dsfact
        lfftnew = lfftori / dsfact

        # Ensure lfftnew is integer-consistent with sft length
        if not np.isclose(np.floor(lfftnew), lfftnew):
            lfftnew_int = int(np.floor(lfftnew))
            lala = len(dtnew * np.arange(lfftnew_int))

            if lala < len(sft):
                lfftnew = int(np.ceil(lfftnew))
            elif lala > len(sft):
                lfftnew = int(np.floor(lfftnew))
            else:
                lfftnew = lfftnew_int
        else:
            lfftnew = int(lfftnew)

    else:
        lfftnew = lfftori
        dtnew = dtori

    return dtnew, lfftnew


def get_sft_sps_and_f_inds(minf,maxf, nsamp,dfr, red,dsfact):
    """
    Translate MATLAB function to Python with 0-based indexing.
    
    Parameters:
    -----------
    freq : array-like
        Frequency range [freq_min, freq_max]
    dsfact : int
        Downsampling factor
        
    Returns:
    --------
    k1, k2, fr1, fr2, kss1, kss2, k1int, k2int : int or float
        Various frequency indices and values
    """
#     nsamp = piahead.nsamples
#     dfr = piahead.deltanu
    inifr0 = 0 * dfr
    finfr0 = (nsamp - 1) * dfr + inifr0
    
    # Convert from MATLAB 1-based to Python 0-based indexing
    k1 = int(np.floor(minf / dfr + 0.0001))
    fr1 = k1 * dfr
    
    k2 = int(np.floor(maxf / dfr + 0.5)) - 1  # MATLAB round for nonnegative frequencies
    
    if dsfact > 1:
        if k2 > nsamp - 1:  # Adjust for 0-based indexing
            k2 = nsamp - 1
            if np.floor((k2 - k1) / 2) * 2 == k2 - k1:
                k2 = k2 - 1
    
    fr2 = k2 * dfr
    
    frss1 = max(fr1, inifr0)
    kss1 = int(np.round(frss1 / (dfr * red)))
    
    frss2 = min(fr2, finfr0)
    kss2 = int(np.round(frss2 / (dfr * red)))
    
    var1 = kss2 - kss1 + 1
    var2 = k2 - k1 + 1
    num = var2 / var1
    
    if var1 != var2 and np.floor(num) != num:
        kss1 = kss1 + 1
        var1 = kss2 - kss1 + 1
        num = var2 / var1
        if np.floor(num) != num:
            kss1 = kss1 + 1
    
    if dsfact > 1:
        f0int = np.floor(fr1)
        k1int = int((fr1 - f0int) / dfr)  # Adjust for 0-based indexing
        k2int = int(np.round((fr2 - f0int) / dfr))  # Adjust for 0-based indexing
    else:
        k1int = k1
        k2int = k2
    
     # Adjust k2 and k2int for Python's exclusive-end slicing convention
    k2 = k2 + 1
    k2int = k2int + 1
    return k1, k2, fr1, fr2, kss1, kss2, k1int, k2int


def test_exp_dist(xv,bins=200):

    # xv = whole_map[(freqs>minf) & (freqs<maxf),:].flatten()
    plt.hist(
        xv,
        bins=bins,
        density=True,
        histtype='step',
        lw=2.0,
        color='tab:green',
        label='data'
    )

    # Theoretical exponential PDF (mean=1)
    xx = np.linspace(0, np.percentile(xv, 99.9), 2000)  # just for drawing the curve nicely
    plt.plot(
        xx,
        np.exp(-xx),
        'r--',
        lw=2.2,
        label=r'$\exp(-x)$'
    )

    plt.xlabel(r'$|{\rm FFT}|^2 / {\rm PSD}$', fontsize=14)
    plt.ylabel('Probability density', fontsize=14)

    plt.grid(True, which='major', alpha=0.35)
    plt.grid(True, which='minor', alpha=0.15)
    plt.minorticks_on()

    # No tail clipping of the data, but you *do* want sane axes for visibility:
    plt.xlim(0, np.percentile(xv, 99.5))
    plt.ylim(bottom=0)

    plt.legend(frameon=True, fontsize=12, loc='upper right')

    plt.tight_layout()

    print("mean:", np.mean(xv))
    print("std:", np.std(xv))
    print("median:", np.median(xv))
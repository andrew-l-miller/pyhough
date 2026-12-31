import numpy as np
from . import physics
import matplotlib.pyplot as plt
from typing import Tuple


def hfdf_hough_transients(peaks, hm_job):
    Day_inSeconds = 86400

    gridk = np.squeeze(hm_job['gridk'])
    minf0 = hm_job['minf']
    maxf0 = hm_job['maxf']
    df = hm_job['df']
    enh = hm_job['frenh']
    braking_index = hm_job['n']
    epoch = hm_job['epoch']
    poww = braking_index - 1

    if braking_index == 5 or braking_index == 3 or braking_index == 7:
        pass
    else:
        # print('chirp, flipping spindowns to spinups')
        gridk = -gridk

    peaks = peaks.copy()
    peaks[0, :] = Day_inSeconds * (peaks[0, :] - epoch)

    if braking_index == 1:
        x = np.log(peaks[1, :])
        minx = np.min(x)
        maxx = np.max(x)
        dx = df * 1 / maxf0
        poww = 1 ### not physical, just to make codes work
    else:
        x = peaks[1, :] ** -poww
        minx = 1 / maxf0 ** poww
        maxx = 1 / minf0 ** poww

        if maxx < minx:
            minx, maxx = maxx, minx

        dx = (poww) * df * 1 / (maxf0) ** (braking_index)
        dx = abs(dx)

    ddx = dx / enh
    inix, finx = minx, maxx

    nbin_x = int(np.ceil((abs(finx - inix)) / ddx))

    ii = np.r_[np.flatnonzero(np.diff(peaks[0, :])), peaks.shape[1] - 1]
    nTimeSteps = len(ii)

    ii0 = 0

    binh_df0 = np.zeros((len(gridk), nbin_x))

    for it in range(nTimeSteps):
        x0_a = ((x[ii0:ii[it]+1] - inix) / ddx)
        t = peaks[0, ii0]
        tddx = t / ddx
        
        for id in range(len(gridk)):
            td = gridk[id] * tddx * poww
            inds = np.round(x0_a - td).astype(int)
            ind_of_inds = np.argwhere(inds >= 0)
            a = inds[ind_of_inds]
            log_inds = a <= nbin_x-1
            a = a[log_inds]
            binh_df0[id, a] = binh_df0[id,a] + 1

        ii0 = ii[it] + 1

    hm_job = hm_job.copy() 
    hm_job['dx'] = dx
    hm_job['gridx'] = np.arange(inix, finx, ddx)

    return binh_df0, hm_job


def LongT_GENERALIZED_fasthough(
    peaks: np.ndarray,
    hm_job: dict,
) -> Tuple[np.ndarray, dict]:
    """
    Python translation of:

        [hfdf_map, hm_job] = LongT_GENERALIZED_fasthough(peaks, hm_job)

    Returns
    -------
    hfdf_map : np.ndarray
        2D Hough map array of shape (nbin_fbandx, len(gridk))
    hm_job : dict
        Same object, updated in-place with:
            - 'dx'
            - 'which_hough'
    """

    peaks = np.asarray(peaks)
    if peaks.shape[0] != 3:
        raise ValueError("peaks must have shape (3, N)")

    n = float(hm_job["n"])
    pow_ = n - 1.0
    epoch = hm_job["epoch"]

    n_peaks = peaks.shape[1]

    # Weights
    weights = np.ones(n_peaks)
    weights[peaks[1, :] < 0] = 0.0

    # Convert time to seconds relative to epoch
    t_sec = (peaks[0, :] - epoch) * 86400.0
    Tmax = np.max(np.abs(t_sec)) if n_peaks > 0 else 0.0

    minf0 = hm_job["minf"]
    maxf0 = hm_job["maxf"]
    df = hm_job["df"]
    enh = hm_job.get("frenh", 1.0)
    fr = peaks[1, :].astype(float)

    # ----- x transform -----
    if n == 1.0:
        xx = np.log(fr)
        dx = df / maxf0
        ddx = dx / enh
        minx0 = np.floor(np.log(minf0) / ddx) * ddx
        maxx0 = np.ceil(np.log(maxf0) / ddx) * ddx
        pow_ = 1.0
    else:
        xx = fr ** (-pow_)
        dx = pow_ * df / (maxf0 ** n)
        ddx = dx / enh
        minx0 = 1.0 / (maxf0 ** pow_)
        maxx0 = 1.0 / (minf0 ** pow_)
        if maxx0 < minx0:
            minx0, maxx0 = maxx0, minx0
        dx = abs(dx)

    gridk = np.asarray(hm_job["gridk"], dtype=float)

    if n == 11.0 / 3.0:
        gridk = -gridk

    sd_belt = (
        int(np.ceil(Tmax * pow_ * np.max(np.abs(gridk)) / ddx) + 10)
        if gridk.size
        else 10
    )

    nbin_fbandx = int(np.ceil(abs(maxx0 - minx0) / ddx))
    inix = minx0 - sd_belt * ddx
    nbin_x = nbin_fbandx + 2 * sd_belt

    # ----- Normalize k grid -----
    if len(gridk) >= 2:
        dk = np.min(np.abs(np.diff(gridk)))
        if dk == 0:
            dk = 1.0
    else:
        dk = 1.0

    xx_norm = (xx - inix) / ddx
    tt_norm = t_sec * dk * pow_ / ddx
    slopes = gridk / dk

    # ----- Build Hough map -----
    hfdf_cols = []

    for s in slopes:
        idx = np.round(xx_norm - tt_norm * s).astype(int)

        valid = (idx >= 0) & (idx < nbin_x) & (weights != 0)
        col = np.bincount(idx[valid], weights=weights[valid], minlength=nbin_x)

        # Remove spindown belts
        col = col[sd_belt: sd_belt + nbin_fbandx]
        hfdf_cols.append(col)

    if hfdf_cols:
        hmap = np.vstack(hfdf_cols)
    else:
        hmap = np.zeros((0, nbin_fbandx))

    # ---- Update hm_job in place ----
    hm_job['gridx'] = np.arange(minx0,maxx0,dx)
    hm_job["dx"] = dx
    hm_job["which_hough"] = "gfh"

    return hmap, hm_job

def make_hm_job_struct(minf, maxf, TFFT, dur, n, ref_perc_time, gridk, epoch):
    
    hm_job = {
        'minf': minf,               # minimum frequency to do the Hough on
        'maxf': maxf,               # maximum frequency to do the Hough on
        'df': 1 / TFFT,             # step in frequency
        'dur': dur,
        'patch': [0, 0],
        'n': n,
        'ref_perc_time': ref_perc_time,
        'frenh': 1,
        'gridk': gridk,
        'epoch': epoch
    }

    return hm_job


def andrew_long_transient_grid_k(Tfft, f0range, f0dotrange, tobs, nb):
    f0min = min(f0range)
    f0max = max(f0range)
    f0dot_min = f0dotrange[0]
    f0dot_max = f0dotrange[1]
    log10fdotmin = np.log10(abs(f0dotrange[0]))
    log10fdotmax = np.log10(abs(f0dotrange[1]))

    randf = f0min + (f0max - f0min) * np.random.rand(10000)
    log10randfdot = log10fdotmin + (log10fdotmax - log10fdotmin) * np.random.rand(10000)

    each_k_step = []
    nk = []
    gridk = []

    for i in range(1):
        kmin = f0dot_min / f0max**nb
        kmax = f0dot_max / f0min**nb

        newk = kmax
        j = 1
        k = []

        while newk >= kmin:
            dk = newk * ((1 + 1 / (Tfft * f0max))**(-nb) - 1)
            each_k_step.append(dk)

            if j == 1:
                k.append(newk)
            else:
                k.append(newk + dk)

            newk = k[j - 1]
            j += 1

        nk.append(len(k))
        gridk.append(k)

    gridk = np.flip(gridk)
    each_k_step = np.abs(np.flip(each_k_step))

    return gridk, each_k_step

def cbc_shorten_gridk(gridk, mink, maxk, frac_around=0.15):
    factor = 1 + frac_around
    kmin = mink / factor
    kmax = maxk * factor
    inddd = np.argmin(np.abs(kmin - gridk))
    ind2 = np.argmin(np.abs(kmax - gridk))
    reduced_gridk = gridk[inddd:ind2 + 1]
    return reduced_gridk

def get_f0_from_x0(x0, n):
    return physics.get_f0_from_x0(x0, n)

import numpy as np
import numba as nb


def LongT_GENERALIZED_fasthough_nonuni(peakss, hm_job, weights=None):
    """
    Creates a x/k Hough map with non-uniform x-grid binning
    
    This code takes as input a peakmap and first transforms t/f --> t/x
    according to the braking index, then maps t/x --> x/k using the Hough
    
    Parameters:
    -----------
    peakss : ndarray
        peaks(3,n) - peaks of the peakmap as [t,fr,amp] 
        (fr corrected for the Doppler effect)
        Row 0: time (MJD)
        Row 1: frequency (Hz)
        Row 2: amplitude or normalized power (ignored unless passed as weights)
    
    hm_job : dict
        Hough map structure containing:
            'minf' : minimum frequency of Hough map (Hz)
            'maxf' : maximum frequency of Hough map (Hz)
            'df' : frequency resolution (1/TFFT) (Hz)
            'dur' : duration of peakmap (s)
            'patch' : [Longitude Latitude] (ecliptic)
            'n' : braking index
            'ref_perc_time' : percentile of reference time [0,1]
            'frenh' : frequency enhancement (1)
            'gridk' : grid on constant k parameter
            'epoch' : reference time (MJD)
    
    weights : array_like or None, optional
        One finite real weight per input point, shape (N,). None (default)
        gives the original number-count map. Pass peakss[2] to accumulate
        powers instead, either for selected peaks or a flattened spectrogram.
        Use normalized (PSD-equalized) powers for comparisons across SFTs.
        Count-based mean, variance and critical ratio are not valid for
        power sums without a corresponding noise model.

    Returns:
    --------
    hfdf : ndarray
        Hough map of summed weights (number counts by default)
    hm_job : dict
        Updated hough map structure with additional fields:
            'gridx' : x-grid values
            'dx' : spacing in x grid (Hz^{1-n})
            'which_hough' : 'gfh_nonuni'
    """
    
    Day_inSeconds = 86400
    
    gridk = hm_job['gridk'].copy()
    braking_index = hm_job['n']
    
    # Flip spindowns to spinups for certain braking indices
    if braking_index not in [5, 3, 7]:
        # disp('chirp, flipping spindowns to spinups')
        gridk = -gridk
    
    pow_val = braking_index - 1
    
    n2 = peakss.shape[1]
    if weights is None:
        weights = np.ones(n2)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (n2,):
            raise ValueError("weights must have shape (number of input points,)")
        if not np.all(np.isfinite(weights)):
            raise ValueError("weights must be finite")
    
    epoch = hm_job['epoch']
    tpeaks = Day_inSeconds * (peakss[0, :] - epoch)
    
    minf0 = hm_job['minf']
    maxf0 = hm_job['maxf']
    df = hm_job['df']
    enh = hm_job['frenh']
    
    if braking_index == 1:  # case of pulsar winds
        xpeaks = np.log(peakss[1, :])
        pow_val = 1  # not physical, negates pow in each expression
    else:
        xpeaks = peakss[1, :] ** (-pow_val)
    
    # Create non-uniform grid
    Nf = int(np.floor((maxf0 - minf0) / df + 1.0 + 1e-12))
    freq_grid = minf0 + df * np.arange(Nf, dtype=float)
    gridx = (np.log(freq_grid) if braking_index == 1
             else np.flip(freq_grid ** (-pow_val)))
    
    # Call the fast vectorized version
    binh_df0 = original_version_nonuni_fast(
        xpeaks, tpeaks, gridk, gridx, weights, braking_index
    )
    
    hfdf = binh_df0
    
    # Update hm_job with output parameters
    hm_job['gridx'] = gridx[:-1]
    hm_job['dx'] = np.diff(gridx)
    hm_job['which_hough'] = 'gfh_nonuni'
    
    return hfdf, hm_job


def _log_histogram_edges(gridx):
    # An exact logarithmic intercept can round just below an edge after
    # log(f) + k*t. Use the same two-ULP tolerance in counts and statistics.
    return np.nextafter(np.nextafter(gridx, -np.inf), -np.inf)


@nb.njit
def count_peaks(xx, tt_norm, slopes, edges, weights):
    """Compiled `discretize_and_accumulate` for all slopes, shape (slopes, bins)."""
    num_bins = len(edges) - 1
    counts = np.zeros((len(slopes), num_bins))
    if num_bins == 0:  # band narrower than one frequency bin
        return counts
    for i in range(len(xx)):
        for ik in range(len(slopes)):
            x0 = xx[i] - tt_norm[i] * slopes[ik]
            if ik == 0:
                b = np.searchsorted(edges, x0, side="right") - 1
                b = min(max(b, 0), num_bins - 1)
            # x0 moves little from one slope to the next, so walk from the last bin
            while b > 0 and x0 < edges[b]:
                b -= 1
            while b < num_bins - 1 and x0 >= edges[b + 1]:
                b += 1
            if edges[b] <= x0 < edges[b + 1]:
                counts[ik, b] += weights[i]
    return counts


def original_version_nonuni_fast(xpeaks, tpeaks, gridk, gridx, weights, braking_index):
    """
    Fast non-uniform x-grid binning, compiled with Numba
    
    Parameters:
    -----------
    xpeaks : array_like
        Transformed peak frequencies (x = f^(-pow))
    tpeaks : array_like
        Peak times in seconds (relative to epoch)
    gridk : array_like
        Grid of k parameter values to search
    gridx : array_like
        Non-uniform x-grid edges
    weights : array_like
        Weight for each peak (usually all 1s)
    braking_index : float
        Braking index
    
    Returns:
    --------
    binh_df0_orig : ndarray
        Hough map of shape (nbin_k, num_bins)
    """
    
    pow_val = 1 if braking_index == 1 else braking_index - 1
    
    # Create bin edges from the grid points
    edges = _log_histogram_edges(gridx) if braking_index == 1 else gridx
    
    # Match the multiplication order used for the expected counts.
    slopes = pow_val * gridk
    tt_norm = tpeaks
    
    return count_peaks(xpeaks, tt_norm, slopes, edges, weights)


def full_power_gfh(alltimes, freqs, normalized_power, hm_job):
    """Accumulate every valid spectrogram pixel on the nonuniform GFH grid.

    Parameters
    ----------
    alltimes : array_like, shape (Nt,)
        SFT timestamps in MJD, using the same epoch as hm_job.
    freqs : array_like, shape (Nf,)
        Positive, strictly increasing frequencies in Hz, common to all SFTs.
        No Doppler correction is performed by this function.
    normalized_power : array_like, shape (Nf, Nt)
        PSD-normalized powers with noise mean one. NaN marks missing/masked
        pixels; zero is a valid power. Mask missing SFTs explicitly with NaN
        or omit their columns. No peak threshold or local maximum is applied.
    hm_job : dict
        Standard nonuniform GFH search settings.

    Returns
    -------
    power_map, count_map, cr_map, hm_job
        Sum of powers P, number of contributing pixels N, and (P-N)/sqrt(N).
        Each map has shape (len(gridk), len(gridx)), with NaN CR for N=0.
        The same hm_job is updated in place with the usual nonuniform grid
        information and statistic='power_sum'.

    Notes
    -----
    Under independent exponential noise of mean one, 2*P is chi-squared
    distributed with 2*N degrees of freedom. CR is standardized in that
    ideal noise model; overlapping SFTs, estimated PSDs and instrumental
    correlations can require a different variance/false-alarm calibration.
    Multiple pixels from one SFT can contribute to a cell. The binning
    convention is identical to LongT_GENERALIZED_fasthough_nonuni.
    """
    times = np.asarray(alltimes, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)):
        raise ValueError("alltimes must be a finite one-dimensional array in MJD")
    if (freqs.ndim != 1 or not np.all(np.isfinite(freqs))
            or np.any(freqs <= 0) or np.any(np.diff(freqs) <= 0)):
        raise ValueError("freqs must be positive, finite and strictly increasing")
    if np.iscomplexobj(normalized_power):
        raise ValueError("normalized_power must be real")
    power = np.asarray(normalized_power, dtype=float)
    if power.shape != (freqs.size, times.size):
        raise ValueError("normalized_power must have shape (len(freqs), len(alltimes))")
    if np.any(np.isinf(power)) or np.any(power < 0):
        raise ValueError("normalized_power must be nonnegative and finite or NaN")

    n = float(hm_job['n'])
    gridk = np.asarray(hm_job['gridk'], dtype=float)
    minf, maxf, df = (float(hm_job[key]) for key in ('minf', 'maxf', 'df'))
    epoch = float(hm_job['epoch'])
    if (not np.all(np.isfinite([n, minf, maxf, df, epoch]))
            or n < 1 or minf <= 0 or maxf < minf or df <= 0):
        raise ValueError("require finite n >= 1, 0 < minf <= maxf, df > 0 and epoch")
    if gridk.ndim != 1 or not np.all(np.isfinite(gridk)):
        raise ValueError("gridk must be a finite one-dimensional array")

    # Use exactly the same grid and slope convention as the peak-count GFH.
    nf = int(np.floor((maxf - minf) / df + 1.0 + 1e-12))
    freq_grid = minf + df * np.arange(nf, dtype=float)
    if n == 1:
        gridx = np.log(freq_grid)
        edges = _log_histogram_edges(gridx)
        xfreqs = np.log(freqs)
        power = np.ascontiguousarray(power.T)
        factor = 1.0
    else:
        gridx = np.flip(freq_grid ** (-(n - 1)))
        edges = gridx
        xfreqs = np.ascontiguousarray(freqs ** (-(n - 1)))[::-1]
        power = np.ascontiguousarray(power.T[:, ::-1])
        factor = n - 1
    signed_k = gridk if n in (3, 5, 7) else -gridk
    tsec = (times - epoch) * 86400.0

    power_map, count_map = _accumulate_full_power(
        xfreqs, tsec, factor * signed_k, edges, power
    )
    cr_map = np.divide(
        power_map - count_map, np.sqrt(count_map),
        out=np.full_like(power_map, np.nan), where=count_map > 0,
    )

    hm_job['gridx'] = gridx[:-1]
    hm_job['dx'] = np.diff(gridx)
    hm_job['which_hough'] = 'gfh_nonuni'
    hm_job['statistic'] = 'power_sum'
    return power_map, count_map, cr_map, hm_job


def full_power_significance(power_map, count_map):
    """Return per-cell upper-tail p-value and Gaussian-equivalent significance.

    For independent unit-mean exponential powers, P=sum(power) follows
    Gamma(N, scale=1), where N is the number of contributing pixels.
    p = Pr(P_noise >= P) and Z = Phi^{-1}(1-p). Unlike the standardized
    critical ratio, Z is exactly standard normal under that continuous
    ideal-noise model, even for a single pixel.

    Inputs have the same shape, with finite nonnegative powers and integer
    nonnegative pixel counts. N=0 returns NaN for both outputs. For extreme
    tails beyond floating-point range, Z can be infinite. The probabilities
    are per template, not corrected for map-wide trials or correlations.
    """
    from scipy.special import gammainc, gammaincc, ndtri

    P = np.asarray(power_map, dtype=float)
    N = np.asarray(count_map, dtype=float)
    if P.shape != N.shape:
        raise ValueError("power_map and count_map must have the same shape")
    if np.any(~np.isfinite(N)) or np.any(N < 0) or np.any(N != np.floor(N)):
        raise ValueError("count_map must contain finite nonnegative integers")
    valid = N > 0
    if np.any(~np.isfinite(P[valid])) or np.any(P[valid] < 0):
        raise ValueError("power_map must be finite and nonnegative where N > 0")

    p = np.full(P.shape, np.nan)
    z = np.full(P.shape, np.nan)
    p[valid] = gammaincc(N[valid], P[valid])
    # Calculate the appropriate tail directly rather than subtracting
    # probabilities close to one (avoids cancellation in either tail).
    lower = gammainc(N[valid], P[valid])
    z[valid] = np.where(p[valid] <= 0.5, -ndtri(p[valid]), ndtri(lower))
    return p, z


@nb.njit
def _accumulate_full_power(xfreqs, tsec, slopes, edges, power):
    """Dense spectrogram accumulation with a monotone bin walk per SFT.

    xfreqs is increasing and power has shape (Nt, Nf) in the same order.
    Unlike the sparse accumulator, there is no flattened time-frequency
    point list and no second pass for occupancy.
    """
    nbins = len(edges) - 1
    sums = np.zeros((len(slopes), nbins))
    counts = np.zeros((len(slopes), nbins), dtype=np.int64)
    if nbins == 0:
        return sums, counts
    for ik in range(len(slopes)):
        for it in range(len(tsec)):
            shift = tsec[it] * slopes[ik]
            b = 0
            for jf in range(len(xfreqs)):
                x0 = xfreqs[jf] - shift
                if x0 < edges[0]:
                    continue
                if x0 >= edges[-1]:
                    break
                while x0 >= edges[b + 1]:
                    b += 1
                value = power[it, jf]
                if not np.isnan(value):
                    sums[ik, b] += value
                    counts[ik, b] += 1
    return sums, counts


def discretize_and_accumulate(xx, tt_norm, slope, bin_edges, num_bins, weights):
    """
    Compute x0 values for this slope and bin them
    
    Parameters:
    -----------
    xx : array_like
        X values (transformed frequencies)
    tt_norm : array_like
        Normalized time values
    slope : float
        Current k slope value
    bin_edges : array_like
        Bin edges for discretization
    num_bins : int
        Number of bins
    weights : array_like
        Weight for each peak
    
    Returns:
    --------
    counts : ndarray
        Histogram counts for this slope
    """
    # Compute x0 values for this slope
    x0s = xx - tt_norm * slope
    
    # Discretize into bins
    # np.digitize returns 1-based indices, subtract 1 for 0-based
    bin_idx = np.digitize(x0s, bin_edges) - 1
    
    # Filter valid bins
    valid = (bin_idx >= 0) & (bin_idx < num_bins)
    
    # Accumulate with weights
    if np.any(valid):
        counts = np.bincount(
            bin_idx[valid], 
            weights=weights[valid], 
            minlength=num_bins
        )[:num_bins]
    else:
        counts = np.zeros(num_bins)
    
    return counts

def plot_hm(hmap,info,physical=True,lab='number count'):
    if physical:
        mcsss = physics.calc_mc_with_k(info['gridk'])
        fffss = get_f0_from_x0(info['gridx'],info['n'])
    else:
        mcsss = info['gridk']
        fffss = info['gridx']
    fig, ax = plt.subplots()#figsize=(0.8 * 16, 0.8 * 9))
    if physical:
        ax.set(ylabel=r"$\mathcal{M}$ $[M_\odot]$", xlabel=r"frequency [Hz]")
    else:
        xlab,ylab = get_hough_axis_labels(info['n'])
        ax.set(ylabel=ylab, xlabel=xlab)
    c = ax.pcolormesh(
        fffss,
        np.squeeze(mcsss),
        hmap,
        cmap="inferno",
        shading="nearest",
    )
    fig.colorbar(c, label=lab)
    plt.yscale('log')
    plt.tight_layout()

from fractions import Fraction

def format_power(p):
    """
    Format exponent p for LaTeX, handling integers and fractions cleanly.
    """
    frac = Fraction(p).limit_denominator()

    if frac.denominator == 1:
        return f"{frac.numerator}"
    else:
        return r"\frac{" + f"{frac.numerator}" + "}{" + f"{frac.denominator}" + "}"

def get_hough_axis_labels(n):
    """
    Returns LaTeX strings for x0 and k axis labels with correct units.
    """

    if n == 1:
        return r"$\ln(f_0/\mathrm{Hz})$", r"$k\;[\mathrm{s}^{-1}]$"

    # exponents
    x_exp = -(n - 1)
    k_exp = 2 - n

    x_exp_str = format_power(x_exp)
    k_exp_str = format_power(k_exp)

    xlabel = rf"$x_0\;[\mathrm{{Hz}}^{{{x_exp_str}}}]$"
    ylabel = rf"$\mathcal{{k}}\;[\mathrm{{Hz}}^{{{k_exp_str}}}]$"

    return xlabel, ylabel

import numpy as np


def vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
    gridx,
    gridk,
    n,
    TFFT,
    basic_info,
    epoch,
    p0_sft,
):
    """
    MU(x,k), SIGMA(x,k) for GFH with per-SFT p0.

    Parameters
    ----------
    gridx : array-like, shape (Nx,)
        Non-uniform x grid used in the Hough map.

    gridk : array-like, shape (Nk,)
        k grid used in the Hough map.

    n : float
        Braking index, with x = f^{-(n-1)} or log(f) for n=1.

    TFFT : float
        FFT duration in seconds. df = 1/TFFT.

    basic_info : object or dict
        Must contain:
            tim       : SFT times in MJD
            freq_band : [fmin, fmax] in Hz
        Optional:
            freqs     : actual eligible FFT frequency bins in Hz. If omitted,
                        use the inclusive grid derived from freq_band and TFFT.

    epoch : float
        Hough reference epoch in MJD.

    p0_sft : float or array-like, shape (Nt,)
        Per-SFT peak-selection probability.

    Returns
    -------
    MU : ndarray, shape (Nx, Nk)
        Expected Hough number count.

    ST : ndarray, shape (Nx, Nk)
        Standard deviation of Hough number count.
    """

    # ---------------------------------------------------------
    # Unpack inputs
    # ---------------------------------------------------------

    if isinstance(basic_info, dict):
        times = np.asarray(basic_info["tim"], dtype=float).reshape(-1)
        fmin, fmax = basic_info["freq_band"]
    else:
        times = np.asarray(basic_info.tim, dtype=float).reshape(-1)
        fmin, fmax = basic_info.freq_band

    tsec = 86400.0 * (times - epoch)

    df = 1.0 / TFFT
    pow_val = n - 1.0

    # ---------------------------------------------------------
    # Shape handling
    # ---------------------------------------------------------

    gridx = np.asarray(gridx, dtype=float).reshape(-1)
    gridk = np.asarray(gridk, dtype=float).reshape(-1)
    p0_sft = np.asarray(p0_sft, dtype=float).reshape(-1)

    Nx = len(gridx)
    Nk = len(gridk)
    Nt = len(tsec)

    if len(p0_sft) == 1:
        p0_sft = np.full(Nt, p0_sft[0], dtype=float)

    if len(p0_sft) != Nt:
        raise ValueError("p0_sft must have length Nt (one value per SFT).")

    if Nx < 2:
        raise ValueError("gridx must have at least 2 elements.")

    # ---------------------------------------------------------
    # Frequency grid
    #
    # MATLAB:
    #
    #     fmin:df:fmax
    #
    # Reproduce the inclusive MATLAB-colon behavior.
    # ---------------------------------------------------------

    Nf = int(np.floor((fmax - fmin) / df + 1.0 + 1e-12))

    f_sample = fmin + df * np.arange(Nf, dtype=float)

    # The Hough edges are determined by the requested frequency band.
    xedges = (_log_histogram_edges(np.log(f_sample)) if n == 1
              else np.flip(f_sample ** (-pow_val)))
    # Optionally restrict opportunities to actual eligible FFT frequency bins.
    available = (basic_info.get("freqs") if isinstance(basic_info, dict)
                 else getattr(basic_info, "freqs", None))
    if available is not None:
        f_sample = np.asarray(available, dtype=float).reshape(-1)
        Nf = f_sample.size

    # ---------------------------------------------------------
    # Output arrays
    # ---------------------------------------------------------

    MU = np.zeros((Nx, Nk), dtype=float)
    VAR = np.zeros((Nx, Nk), dtype=float)

    # Frequency -> x
    x_sample = np.log(f_sample) if n == 1 else f_sample ** (-pow_val)

    # ---------------------------------------------------------
    # Per-SFT probabilities repeated over frequency
    #
    # MATLAB:
    #
    #     p0_vec = repmat(p0_sft, Nf, 1);
    #
    # Because x0_grid(:) uses MATLAB column-major ordering,
    # this must be:
    #
    #     [all times at f1,
    #      all times at f2,
    #      ...]
    # ---------------------------------------------------------

    p0_vec = np.tile(p0_sft, Nf)

    q0_vec = p0_vec * (1.0 - p0_vec)

    # ---------------------------------------------------------
    # Match MATLAB sign convention for chirps
    # ---------------------------------------------------------

    if n not in (3, 5, 7):
        gridk = -gridk
    if n == 1:
        pow_val = 1.0

    # ---------------------------------------------------------
    # Loop over k
    # ---------------------------------------------------------

    for ik, k in enumerate(gridk):

        # MATLAB:
        #
        # x0_grid = x_sample.' - pow*k.*tsec
        #
        # Gives Nt x Nf
        x0_grid = (
            x_sample[np.newaxis, :]
            - pow_val * k * tsec[:, np.newaxis]
        )

        # MATLAB x0_grid(:) is COLUMN-MAJOR.
        x0_vec = x0_grid.ravel(order="F")

        # -----------------------------------------------------
        # MATLAB discretize(x0_vec, xedges)
        #
        # Bins are:
        #
        #   xedges[i] <= x < xedges[i+1]
        #
        # np.searchsorted(..., side="right") - 1 gives
        # zero-based bin indices with the same convention.
        # -----------------------------------------------------

        bin_idx = (
            np.searchsorted(
                xedges,
                x0_vec,
                side="right",
            )
            - 1
        )

        # Valid Hough bins are 0 ... Nx-1.
        #
        # Critically, MATLAB code explicitly excludes:
        #
        #     x0_vec == xedges(end)
        #
        # so require x0 < uppermost x edge.
        valid = (
            (bin_idx >= 0)
            & (bin_idx < Nx)
            & (x0_vec < xedges[-1])
        )

        # MATLAB accumarray()
        MU[:, ik] = np.bincount(
            bin_idx[valid],
            weights=p0_vec[valid],
            minlength=Nx,
        )[:Nx]

        VAR[:, ik] = np.bincount(
            bin_idx[valid],
            weights=q0_vec[valid],
            minlength=Nx,
        )[:Nx]

    ST = np.sqrt(VAR)

    return MU, ST


from numba import njit

@njit
def _compute_mu_var_numba(gridx, gridk, tsec, x_sample,
                          xedges, p0_sft, pow_val):

    Nx, Nk = len(gridx), len(gridk)
    Nt, Nf = len(tsec), len(x_sample)
    Ne = len(xedges)

    MU = np.zeros((Nx, Nk))
    VAR = np.zeros((Nx, Nk))

    for ik in range(Nk):
        k = gridk[ik]

        for it in range(Nt):
            shift = pow_val * k * tsec[it]
            p = p0_sft[it]
            q = p * (1.0 - p)

            ix = 0

            # Reverse frequency order: x0 increases monotonically
            for jf in range(Nf - 1, -1, -1):
                x0 = x_sample[jf] - shift

                if x0 < xedges[0]:
                    continue
                if x0 >= xedges[-1]:
                    break

                while ix + 1 < Ne and x0 >= xedges[ix + 1]:
                    ix += 1

                if 0 <= ix < Nx:
                    MU[ix, ik] += p
                    VAR[ix, ik] += q

    return MU, VAR


def FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
    gridx, gridk, pow_val, TFFT, basic_info, epoch, p0_sft
):
    """
    Compute MU and ST for GFH with per-SFT p0.
    pow_val = n - 1 (e.g., 2 for n=3; 0 for exponential spin-down).
    basic_info may optionally include freqs, the actual eligible FFT bins.
    Returns arrays of shape (Nx, Nk).
    """

    if isinstance(basic_info, dict):
        times = np.asarray(basic_info["tim"], dtype=float).reshape(-1)
        fmin, fmax = basic_info["freq_band"]
    else:
        times = np.asarray(basic_info.tim, dtype=float).reshape(-1)
        fmin, fmax = basic_info.freq_band

    tsec = 86400.0 * (times - epoch)
    df = 1.0 / TFFT

    gridx = np.asarray(gridx, dtype=float).reshape(-1)
    gridk = np.asarray(gridk, dtype=float).reshape(-1)
    p0_sft = np.asarray(p0_sft, dtype=float).reshape(-1)

    Nt = len(tsec)

    if len(p0_sft) == 1:
        p0_sft = np.full(Nt, p0_sft[0])

    if len(p0_sft) != Nt:
        raise ValueError("p0_sft must have length Nt (one value per SFT).")

    if len(gridx) < 2:
        raise ValueError("gridx must have at least 2 elements.")

    Nf = int(np.floor((fmax - fmin) / df + 1.0 + 1e-12))
    f_sample = fmin + df * np.arange(Nf, dtype=float)

    exponential = pow_val == 0
    xedges = (_log_histogram_edges(np.log(f_sample)) if exponential
              else np.flip(f_sample ** (-pow_val)))
    available = (basic_info.get("freqs") if isinstance(basic_info, dict)
                 else getattr(basic_info, "freqs", None))
    if available is not None:
        f_sample = np.sort(np.asarray(available, dtype=float).reshape(-1))
    # The compiled loop scans reversed x_sample in increasing x order.
    x_sample = (np.log(f_sample[::-1]) if exponential
                else f_sample ** (-pow_val))

    # Match original chirp sign convention
    if pow_val not in (2, 4, 6):
        gridk = -gridk
    if exponential:
        pow_val = 1.0

    MU, VAR = _compute_mu_var_numba(
        gridx, gridk, tsec, x_sample,
        xedges, p0_sft, pow_val
    )

    ST = np.sqrt(VAR)
    return MU, ST

def plot_hm_mc_tc(hmap, gridx, gridk, dx=None, n=11/3,lab="Number count"):
    """Plot a BinaryGFH map in chirp mass vs. time to coalescence."""

    if not np.isclose(n, 11/3):
        raise ValueError("This transformation requires n=11/3.")
    from pyhough import physics

    x = np.asarray(gridx).ravel()
    k = np.asarray(gridk).ravel()

    if np.any(k <= 0):
        raise ValueError("Chirp k values must be positive.")

    def edges(a):
        return np.r_[a[0] - (a[1]-a[0])/2,
                     (a[1:] + a[:-1])/2,
                     a[-1] + (a[-1]-a[-2])/2]

    xe = edges(x) if dx is None else np.r_[x, x[-1] + np.ravel(dx)[-1]]
    ke = edges(k)

    if ke[0] <= 0:
        ke[0] = k[0]**2 / ke[1]

    X, K = np.meshgrid(xe, ke)

    mc = np.asarray(physics.calc_mc_with_k(K), dtype=float)
    f0 = physics.get_f0_from_x0(X, n)
    tau = np.asarray(physics.calc_time_to_coalescence(mc, f0), dtype=float)

    fig, ax = plt.subplots()
    c = ax.pcolormesh(tau, mc, hmap, shading="flat", cmap="inferno")

    ax.set_xlabel(r"Time to coalescence $\tau_c$ [s]")
    ax.set_ylabel(r"Chirp mass $\mathcal{M}$ [$M_\odot$]")
    ax.set_yscale("log")

    fig.colorbar(c, ax=ax, label=lab)
    fig.tight_layout()

    return fig, ax

def get_tc_recovery(hmap, info, mc_inj, f0_inj, offset):
    """Evaluate BinaryGFH injection recovery in coalescence-time bins."""

    from pyhough import physics

    n = info["n"]
    i, j = np.unravel_index(np.nanargmax(hmap), hmap.shape)

    k_rec = np.ravel(info["gridk"])[i]
    x_rec = info["gridx"][j]
    dx = np.broadcast_to(info["dx"], np.shape(info["gridx"]))[j]

    # Nonuniform GFH stores lower bin edges, not centres
    if info["which_hough"] == "gfh_nonuni":
        x_rec += dx/2

    # Recovered parameters
    mc_rec = physics.calc_mc_with_k(k_rec)
    f_rec = physics.get_f0_from_x0(x_rec, n)
    tau_rec = physics.calc_time_to_coalescence(mc_rec, f_rec)

    # Theoretical injection time to coalescence at the Hough epoch
    tau_expected = physics.calc_time_to_coalescence(mc_inj, f0_inj) - offset

    # Local time-bin width
    f_edges = physics.get_f0_from_x0(
        np.array([x_rec - dx/2, x_rec + dx/2]), n
    )
    dtau = abs(np.diff(
        physics.calc_time_to_coalescence(mc_rec, f_edges)
    )[0])

    return {
        "mc_rec": mc_rec,
        "f_rec": f_rec,
        "tau_rec": tau_rec,
        "tau_expected": tau_expected,
        "dtau": dtau,
        "tau_error_s": tau_rec - tau_expected,
        "tau_error_bins": (tau_rec - tau_expected)/dtau,
        "max_count": hmap[i, j],
    }
import numpy as np
from numba import njit
from pyhough import pm
import matplotlib.pyplot as plt

# def hfdf_hough_spectrogram(times,freqs,power,Tsft,sdgrid,threshold,vec_n,vels,ref_perc_time):
# #### times: unique times array
# #### freqs: unique freqs array
# #### power: spectrogram of size len(freqs) x len(times)
#     inif = np.min(freqs)
#     finf = np.max(freqs)
#     df = 1/Tsft
#     Nsds = len(sdgrid)
#     Ntts = len(times)

#     Nf0s = int(np.ceil((finf-inif)/df))

#     binh_df0 = np.zeros((Nsds,Nf0s))
#     t0 = np.percentile(times,ref_perc_time)

#     times = times - t0
#     for t in range(Ntts):
#         inds_above_thr = np.array(select_local_max(power[:,t],threshold))
#         if inds_above_thr.shape[0] == 0:
#             continue
        
#         freqs_peaks = freqs[inds_above_thr]
#         freqs_dopp_corr = pm.remove_doppler(freqs_peaks,vec_n,vels[:,t])
#         these_fs = ( freqs_dopp_corr - inif ) / df 
#         tt_df = times[t] / df
#         for k in range(Nsds):
#             td = sdgrid[k] * tt_df
#             inds = np.round(these_fs - td).astype(int) ### f = f0 + fdot(t-t0) solve for f0, f0 = f - fdot(t-t0)
#             ind_of_inds = np.argwhere(inds>=0)
#             a = inds[ind_of_inds]
#             log_inds = a <= Nf0s-1
#             a = a[log_inds]
#             binh_df0[k,a] = binh_df0[k,a] + 1
    
#     return binh_df0


def hfdf_hough(times,peak_freqs,Tsft,sdgrid,t0):

    inif = np.min(peak_freqs)
    finf = np.max(peak_freqs)
    df = 1/Tsft
    Nsds = len(sdgrid)
    Nf0s = int(np.rint((finf-inif)/df)) + 1

    binh_df0 = np.zeros((Nsds,Nf0s))
    # t0 = np.percentile(times,ref_perc_time)

    ii0 = 0
    ii = np.r_[np.flatnonzero(np.diff(times)), len(times)-1]
    times = times - t0
    Ntts = len(ii)
    for t in range(Ntts):
        these_fs = ( peak_freqs[ii0:ii[t]+1] - inif ) / df 
        tt_df = times[ii0] / df
        for k in range(Nsds):
            td = sdgrid[k] * tt_df
            inds = np.round(these_fs - td).astype(int) ### f = f0 + fdot(t-t0) solve for f0, f0 = f - fdot(t-t0)
            ind_of_inds = np.argwhere(inds>=0)
            a = inds[ind_of_inds]
            log_inds = a <= Nf0s-1
            a = a[log_inds]
            binh_df0[k,a] = binh_df0[k,a] + 1
            
            
        ii0 = ii[t]+1
    return binh_df0

def hfdf_hough_numpy(times, peak_freqs, Tsft, sdgrid, t0):
    """NumPy reference FrequencyHough using vectorized projection and accumulation.

    Input: flat peak timestamps (seconds), Doppler-corrected frequencies
    (Hz), FFT duration (s), signed frequency derivatives (Hz/s), and
    reference epoch (seconds). Peaks of each FFT must be contiguous.
    Returns a map with rows = derivatives and columns = frequency bins.
    Uses exactly the legacy grid, rounding, and one vote per FFT per bin.
    """
    times, peak_freqs, sdgrid = map(np.asarray, (times, peak_freqs, sdgrid))
    df = 1 / Tsft
    minf = np.min(peak_freqs)
    nf = int(np.rint((np.max(peak_freqs) - minf) / df)) + 1

    # Identify consecutive FFT groups and sort their peaks by frequency.
    # Sorting once makes repeated votes adjacent for every trial slope.
    new_fft = np.r_[True, times[1:] != times[:-1]]
    fft_index = np.cumsum(new_fft)
    order = np.lexsort((peak_freqs, fft_index))
    fft_index = fft_index[order]
    new_fft = np.r_[True, fft_index[1:] != fft_index[:-1]]

    # Keep the floating-point operation order of the original implementation.
    freq_bins = (peak_freqs[order] - minf) / df
    group_times = (times - t0)[np.r_[True, times[1:] != times[:-1]]] / df
    time_bins = group_times[fft_index - 1]
    hmap = np.zeros((len(sdgrid), nf))

    for j, slope in enumerate(sdgrid):
        # Project each peak, round to the nearest bin (ties to even).
        bins = np.round(freq_bins - slope * time_bins).astype(int)

        # Count each FFT at most once per bin; discard out-of-map votes.
        unique_vote = np.r_[True, bins[1:] != bins[:-1]] | new_fft
        valid = unique_vote & (bins >= 0) & (bins < nf)
        hmap[j] = np.bincount(bins[valid], minlength=nf)

    return hmap



@njit(cache=True)
def _count_fh(freq_bins, group_times, offsets, slopes, nf):
    """Compiled projection and accumulation, one vote per FFT per bin."""
    counts = np.zeros((len(slopes), nf))
    last_seen = np.empty(nf, dtype=np.int64)
    for j in range(len(slopes)):
        last_seen.fill(-1)
        for i in range(len(group_times)):
            shift = slopes[j] * group_times[i]
            for p in range(offsets[i], offsets[i + 1]):
                # Round to nearest even, matching NumPy's round convention.
                projected_bin = np.rint(freq_bins[p] - shift)
                if 0 <= projected_bin < nf:
                    b = int(projected_bin)
                    if last_seen[b] != i:
                        counts[j, b] += 1
                        last_seen[b] = i
    return counts


def hfdf_hough_fast(times, peak_freqs, Tsft, sdgrid, t0):
    """FrequencyHough using a compiled counting loop for float64 peakmaps.

    Input and output follow hfdf_hough_numpy and the original hfdf_hough.
    Other input dtypes use the NumPy implementation to preserve its
    floating-point promotion and rounding semantics.
    """
    times, peak_freqs, sdgrid = map(np.asarray, (times, peak_freqs, sdgrid))
    if any(a.dtype != np.float64 for a in (times, peak_freqs, sdgrid)):
        return hfdf_hough_numpy(times, peak_freqs, Tsft, sdgrid, t0)

    df = 1 / Tsft
    minf = np.min(peak_freqs)
    nf = int(np.rint((np.max(peak_freqs) - minf) / df)) + 1

    # Each consecutive group of peaks with the same timestamp is one FFT.
    offsets = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1, len(times)]
    group_times = (times - t0)[offsets[:-1]] / df
    freq_bins = (peak_freqs - minf) / df

    return _count_fh(freq_bins, group_times, offsets, sdgrid, nf)


def make_sd_grid(sig_fdot,dsd):
    min_fdot_search = sig_fdot * 10
    max_fdot_search = np.abs(sig_fdot * 10)
    if min_fdot_search == 0:
        min_fdot_search = -10 * dsd
        max_fdot_search = 10 * dsd
    sdgrid = np.arange(min_fdot_search,max_fdot_search,dsd)
    return sdgrid

def make_fdotmin_fdotmax_grid(minfdot,maxfdot,dsd):
    return np.arange(minfdot,maxfdot,dsd)


def plot_hm(fs, sds, hmap, fmean=None, *, ax=None, vmin=None, vmax=None,
            colorbar=True, cmap="inferno"):
    """Plot a frequency-spin-down Hough map and return its QuadMesh.

    Supply ax to draw on an existing subplot. Set the same vmin and vmax
    for multiple maps to compare their counts on a common color scale.
    With colorbar=False, add a shared colorbar using fig.colorbar(mesh).
    Without these options, the function creates its usual standalone plot.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax.set(ylabel="Spin-down [Hz/s]", xlabel="Frequency [Hz]")
    mesh = ax.pcolormesh(
        fs,
        sds,
        hmap,
        cmap=cmap,
        shading="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    if colorbar:
        fig.colorbar(mesh, ax=ax, label="number count")
    if fmean is not None:
        ax.set(xlim=(fmean-0.05, fmean+0.05))
    # Leave layout management to the caller when using existing axes.
    if standalone:
        fig.tight_layout()
    return mesh

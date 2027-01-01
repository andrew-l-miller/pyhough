"""Multi-resolution GFH for inspirals (df/dt = k f**n, n > 1, k >= 0).

Each template selects one measured Fourier bin per eligible SFT. Frequency
bands own disjoint half-open intervals [low, high); padding is used only for
local-maximum selection. All times are FFT midpoints in seconds, in the same
time system as the reference epoch. This is a separate template-centre voting
algorithm, not an interpolation of the legacy GFH histogram.
"""
from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
except ImportError:  # portable reference path
    def njit(function):
        return function


@dataclass
class SFTBand:
    """One set of SFTs, all of the same duration, with explicit band ownership.

    Construct using make_band(), which validates frequency coverage, removes
    padding and calculates the peakmap. Values have shape (frequency, time).
    """
    times: np.ndarray
    duration: float
    low: float
    high: float
    lower: np.ndarray
    upper: np.ndarray
    values: np.ndarray
    probability: np.ndarray
    weights: np.ndarray
    mode: str


@dataclass
class GFHResult:
    """Maps have shape (len(gridk), len(gridx)); gridx contains centres."""
    gridx: np.ndarray
    gridk: np.ndarray
    epoch: float
    n: float
    counts: np.ndarray
    mu: np.ndarray
    variance: np.ndarray
    n_terms: np.ndarray
    cr: np.ndarray

    @property
    def sigma(self):
        return np.sqrt(self.variance)


def recommend_fft_durations(edges, kmax, n=11/3, drift_bins=1.0):
    """Largest power-of-two SFT durations permitted by the drift criterion.

    For each band use its upper frequency and the largest searched k.
    Durations are in seconds; choose a sampling rate compatible with them.
    """
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
            or np.any(edges <= 0) or np.any(np.diff(edges) <= 0)
            or not np.isfinite(kmax) or kmax <= 0 or not np.isfinite(n) or n <= 1
            or not np.isfinite(drift_bins) or drift_bins <= 0):
        raise ValueError("Need increasing positive edges, kmax > 0, n > 1 and drift_bins > 0")
    limit = np.sqrt(drift_bins / (kmax * edges[1:]**n))
    return 2.0**np.floor(np.log2(limit))


def make_band(times, freqs, normalized_power, duration, low, high, *,
              threshold=2.5, p0=None, weights=1.0, valid=None, mode="peaks"):
    """Build one resolution of a variable-duration peakmap.

    freqs: increasing FFT-bin centres in Hz, with guard bins at both ends.
    power: normalized linear power (frequency x time). Provide enough guard
        bins that every Fourier bin intersecting [low, high) has neighbours.
    times: SFT midpoints in seconds (GPS or relative); valid masks whole SFTs.
    p0: scalar or one per SFT; default empirical selected-peak fraction.
        For independent exponential powers an analytical choice is
        exp(-threshold) - exp(-2*threshold) + exp(-3*threshold)/3.
        Estimate independently if calibrated null tails are needed.
    weights: nonnegative scalar or one weight per SFT, fixed independently
        of searched power; use the same weights for counts, mean and variance.
    mode: "peaks" (local maxima above threshold) or "power" (all powers).
        In power mode p0 is not used; assume independent unit exponential noise.
    """
    t = np.asarray(times, dtype=float)
    f = np.asarray(freqs, dtype=float)
    power = np.asarray(normalized_power, dtype=float)
    if (not np.isfinite(duration) or duration <= 0 or not np.isfinite(low)
            or not np.isfinite(high) or not 0 < low < high):
        raise ValueError("Need positive duration and 0 < low < high")
    if (t.ndim != 1 or f.ndim != 1 or len(f) < 3
            or power.shape != (len(f), len(t))
            or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or not np.all(np.isfinite(f))):
        raise ValueError("Require increasing FFT midpoints and power[frequency, time]")
    df = 1.0 / duration
    if not np.allclose(np.diff(f), df, rtol=1e-8, atol=1e-10*df):
        raise ValueError("Frequency spacing must equal 1 / duration")
    if mode not in ("peaks", "power"):
        raise ValueError("mode must be 'peaks' or 'power'")
    if mode == "power" and p0 is not None:
        raise ValueError("p0 applies only to peak counting")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative")
    # Midpoints give exactly shared edges even for non-binary FFT durations.
    mid = (f[1:] + f[:-1]) / 2
    if low < mid[0] or high > mid[-1]:
        raise ValueError("Insufficient guard bins: pad the spectrogram before selecting peaks")
    lo = np.maximum(mid[:-1], low)
    hi = np.minimum(mid[1:], high)
    keep = hi > lo
    if not np.any(keep):
        raise ValueError("No eligible bins in band")
    if valid is None:
        valid = np.ones(len(t), dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != t.shape:
            raise ValueError("valid must contain one flag per FFT")
    w = np.broadcast_to(np.asarray(weights, dtype=float), t.shape).copy()
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite and nonnegative")
    # Zero weight means an excluded FFT. Keep no-data FFTs out of the null model.
    valid = valid & (w > 0)
    power = power[:, valid]
    if not np.all(np.isfinite(power)) or np.any(power < 0):
        raise ValueError("Valid normalized powers must be finite and nonnegative")
    if mode == "peaks":
        selected = ((power[1:-1] > threshold) &
                    (power[1:-1] > power[:-2]) &
                    (power[1:-1] > power[2:]))[keep]
        values = selected.astype(float)
        if p0 is None:
            prob = values.mean(axis=0)
        else:
            prob = np.broadcast_to(np.asarray(p0, dtype=float), t.shape)[valid].copy()
        if not np.all(np.isfinite(prob)) or np.any((prob < 0) | (prob > 1)):
            raise ValueError("p0 must lie in [0, 1]")
    else:
        values = power[1:-1][keep]
        prob = np.ones(np.count_nonzero(valid))
    return SFTBand(t[valid].copy(), float(duration), float(low), float(high),
                   lo[keep], hi[keep], np.ascontiguousarray(values),
                   prob, w[valid], mode)


def _check_bands(bands):
    bands = sorted(bands, key=lambda b: b.low)
    if not bands or not any(len(b.times) for b in bands):
        raise ValueError("Need at least one valid FFT")
    if any(a.high > b.low for a, b in zip(bands[:-1], bands[1:])):
        raise ValueError("Search bands overlap; use disjoint [low, high) intervals")
    if len({b.mode for b in bands}) != 1:
        raise ValueError("Do not mix peak and full-power statistics in one map")
    return bands


def make_grid(bands, kmin, kmax, epoch, n=11/3, *,
              reference_band=None, mismatch=0.5, max_cells=5_000_000):
    """Conservative template-centre grid from the narrowest local x-bin.

    A nearest template has |delta x0| + (n-1)*|delta k|*max|t-epoch|
    <= mismatch * min(full Fourier-bin width in x). This is a conservative
    transformed-coordinate criterion, not a guarantee of zero peak-count loss.
    Use explicit reference_band if reference frequencies lie outside the data
    bands. Uniform x spacing can oversample; optimized placement is future work.
    """
    bands = _check_bands(bands)
    if (not np.isfinite(n) or n <= 1 or not np.isfinite(epoch)
            or not np.isfinite(kmin) or not np.isfinite(kmax) or not 0 <= kmin <= kmax
            or not np.isfinite(mismatch) or mismatch <= 0):
        raise ValueError("Invalid n, epoch, k range or mismatch")
    fmin, fmax = reference_band if reference_band is not None else (bands[0].low, bands[-1].high)
    if not (np.isfinite(fmin) and np.isfinite(fmax) and 0 < fmin < fmax):
        raise ValueError("Invalid reference frequency range")
    # A derivative bound evaluated at the high-frequency edge of each full
    # Fourier bin. Do not let a clipped, tiny partial edge bin dictate spacing.
    dx_min = min((n-1) / b.duration * (b.high + 1/b.duration)**(-n) for b in bands if len(b.times))
    dx_max = mismatch * dx_min
    tmax = max(np.max(np.abs(b.times-epoch)) for b in bands if len(b.times))
    xmin, xmax = fmax**(1-n), fmin**(1-n)
    nx = max(2, int(np.ceil((xmax-xmin)/dx_max))+1)
    nk = 1 if kmin == kmax else max(2, int(np.ceil((kmax-kmin)*(n-1)*tmax/dx_max))+1)
    if nx*nk > max_cells:
        raise ValueError(f"Grid has {nx*nk:,} cells; narrow reference band/k range or raise max_cells")
    return np.linspace(xmin, xmax, nx), np.linspace(kmin, kmax, nk)


@njit
def _range_add(row, gridx, low, high, value):
    # f in [f_low, f_high) means x in (x_low, x_high].
    left = np.searchsorted(gridx, low, side="right")
    right = np.searchsorted(gridx, high, side="right")
    if right > left:
        row[left] += value
        row[right] -= value


@njit
def _accumulate_band(gridx, gridk, t, xlow, xhigh, values, prob, weights,
                     n, duration, guard, is_power, counts, mu, var, terms):
    for ik in range(len(gridk)):
        slope = (n-1)*gridk[ik]
        # Require track to stay in its owned band for the entire SFT if guard
        # is enabled. This prevents cross-resolution reuse near band crossings.
        margin = slope*duration/2 if guard else 0.0
        for it in range(len(t)):
            shift = slope*t[it]
            lower = xlow[-1] + shift + margin
            upper = xhigh[0] + shift - margin
            if upper <= lower:
                continue
            w = weights[it]
            p = prob[it]
            _range_add(mu[ik], gridx, lower, upper, w*p)
            _range_add(var[ik], gridx, lower, upper,
                       w*w if is_power else w*w*p*(1-p))
            _range_add(terms[ik], gridx, lower, upper, 1.0)
            for j in range(len(xlow)):
                if values[j, it] != 0:
                    lo = max(xlow[j]+shift, lower)
                    hi = min(xhigh[j]+shift, upper)
                    if hi > lo:
                        _range_add(counts[ik], gridx, lo, hi, w*values[j, it])


def variable_fft_gfh(bands, gridx, gridk, epoch=0.0, n=11/3, *, guard_crossings=True):
    """Accumulate votes from all resolutions directly onto template centres.

    gridx is an increasing positive array of x0=f0**(1-n), gridk is an
    increasing nonnegative array of inspiral coefficients. Times/epoch are
    seconds, NOT MJD. A peak votes over its exact transformed FFT-bin interval.
    For each SFT a template selects at most one bin; no histogram interpolation.
    guard_crossings excludes SFTs whose template crosses an ownership edge
    (including the global band edges), preventing cross-band shared intervals.
    Null variance assumes independent SFT contributions and fixed weights;
    overlapping SFTs, PSD estimates and empirical p0 can affect the null tails.
    CR is NaN where the independent-noise variance is zero.
    """
    bands = _check_bands(bands)
    gx, gk = np.asarray(gridx, dtype=float), np.asarray(gridk, dtype=float)
    if (gx.ndim != 1 or gk.ndim != 1 or not len(gx) or not len(gk)
            or not np.all(np.isfinite(gx)) or not np.all(np.isfinite(gk))
            or np.any(gx <= 0) or np.any(gk < 0)
            or np.any(np.diff(gx) <= 0) or np.any(np.diff(gk) <= 0)
            or not np.isfinite(n) or n <= 1 or not np.isfinite(epoch)):
        raise ValueError("Need sorted unique positive gridx, nonnegative gridk, n>1 and finite epoch")
    shape = (len(gk), len(gx)+1)
    counts, mu, var, terms = (np.zeros(shape) for _ in range(4))
    for b in bands:
        _accumulate_band(gx, gk, b.times-epoch, b.upper**(1-n), b.lower**(1-n),
                         b.values, b.probability, b.weights, n, b.duration,
                         guard_crossings, b.mode == "power", counts, mu, var, terms)
    counts, mu, var, terms = (np.cumsum(a[:, :-1], axis=1) for a in (counts, mu, var, terms))
    terms = np.rint(terms).astype(np.int64)
    counts[terms == 0] = mu[terms == 0] = var[terms == 0] = 0
    # Floating cancellation at the end of range-add intervals.
    var = np.maximum(var, 0)
    cr = np.full(var.shape, np.nan)
    np.divide(counts-mu, np.sqrt(var), out=cr, where=var > 0)
    return GFHResult(gx.copy(), gk.copy(), float(epoch), float(n), counts, mu, var, terms, cr)

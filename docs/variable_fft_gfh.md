# Variable-duration Generalized Frequency-Hough (experimental)

`pyhough.variable_gfh` searches a single set of inspiral templates using
SFTs of different durations. It does **not** construct or interpolate
separate Hough maps. Existing fixed-duration GFH APIs remain unchanged.

## Search and example

For an inspiral, df/dt = k f^n (n = 11/3), so the allowed FFT duration
decreases with frequency. The helper `recommend_fft_durations` chooses
powers of two using TFFT^2 * k_max * f_high^n <= 1 in each requested band.
Choose the frequency edges, mass range, and a search duration appropriate
for the whole band. The Fourier transforms in each band use the same
underlying strain, so perform the usual high-pass filtering and data-quality
checks first.

Example adapting the GW170817 tutorial (assumes `strain`, `fs`, `gps_start`
from the data-loading section, and a selected stretch beginning at
`t_start` in GPS seconds). The following chooses the search configuration
and calculates the spectrograms once; repeat the per-stretch part on all
stretches when doing a search. Lower the high-pass cutoff if extending the
band lower than 30 Hz.

```python
import numpy as np
from scipy.signal import spectrogram
from pyhough import physics, variable_gfh as vgfh

n = 11/3
edges = np.array([30., 40., 50., 60.])
mc_min, mc_max = 1.0, 1.5
kmin, kmax = float(physics.calc_k(mc_min)), float(physics.calc_k(mc_max))
dur = np.floor(physics.calc_time_to_coalescence(mc_min, edges[0])
               - physics.calc_time_to_coalescence(mc_min, edges[-1]))
durations = vgfh.recommend_fft_durations(edges, kmax, n)
print("FFT durations:", durations)

# Once per detector; keep two padding bins for local-maximum selection.
spectra = []
for lo, hi, T in zip(edges[:-1], edges[1:], durations):
    f, t, power = spectrogram(strain["L1"], fs=fs, window="hann",
                              nperseg=int(T*fs), noverlap=int(T*fs)//2)
    keep = (f >= lo-2/T) & (f <= hi+2/T)
    spectra.append((lo, hi, T, f[keep], t+gps_start, power[keep]))

# Per stretch: assume the data-quality checks in the tutorial have already
# been applied. Exclude any FFT intersecting invalid data using valid=...
# in make_band() or filtering the corresponding time/power arrays.
bands = []
for lo, hi, T, f, t, power in spectra:
    inside = (t-T/2 >= t_start) & (t+T/2 <= t_start+dur)
    before = (t-T/2 >= t_start-dur) & (t+T/2 <= t_start)
    after = (t-T/2 >= t_start+dur) & (t+T/2 <= t_start+2*dur)
    training = before | after
    if not np.any(training) or not np.any(inside):
        raise ValueError("Need valid off-source and on-source FFTs")
    psd = np.median(power[:, training], axis=1) / np.log(2)
    if not np.all(np.isfinite(psd) & (psd > 0)):
        raise ValueError("Invalid off-source PSD; check data quality")

    # Off-source peak probability: shared across SFTs in this band.
    # This is preferable to the independent-bin analytical probability
    # for Hann-windowed data, where neighbouring bins are correlated.
    train_band = vgfh.make_band(t[training], f, power[:,training]/psd[:,None],
                                 T, lo, hi)
    p0 = train_band.probability.mean()
    bands.append(vgfh.make_band(t[inside], f, power[:,inside]/psd[:,None],
                                 T, lo, hi, p0=p0))

epoch = t_start + dur/2  # GPS seconds, not MJD
gridx, gridk = vgfh.make_grid(bands, kmin, kmax, epoch, n)
result = vgfh.variable_fft_gfh(bands, gridx, gridk, epoch, n)

# All arrays are indexed [chirp-mass grid index, x0 grid index].
i, j = np.unravel_index(np.nanargmax(result.cr), result.cr.shape)
mc = physics.calc_mc_with_k(gridk[i])
f0 = gridx[j]**(1/(1-n))
tc = epoch + gridx[j]/((n-1)*gridk[i])
print(f"CR={result.cr[i,j]:.2f}, Mc={mc:.4f}, f0={f0:.3f} Hz, tc={tc:.3f}")

import matplotlib.pyplot as plt
plt.pcolormesh(gridx**(1/(1-n)), physics.calc_mc_with_k(gridk),
               result.cr, shading="auto")
plt.xlabel("Reference frequency [Hz]")
plt.ylabel("Chirp mass [solar masses]")
plt.colorbar(label="CR")
plt.show()
```

## Geometry and noise model

The ownership bands are disjoint half-open physical frequency intervals
[low, high); neighbouring bands may have different FFT duration and
frequency spacing. Every eligible FFT bin has its usual frequency interval
clipped to its band ownership. The padded spectrum enables local-maximum
selection at the search edges, but does not enlarge the searched band.
The outermost upper frequency edge is exclusive (e.g. 60 Hz itself is
outside a [30, 60) track-frequency range, although the 60-Hz FFT bin can
contribute). To include a broader range, specify its physical upper edge.

For each bin [a,b), in x = f^(1-n) the vote is over (b^(1-n),a^(1-n)].
The interval is shifted to the reference epoch for each k. Range updates
on the sorted template-centre grid accumulate every compatible vote
without interpolating maps. A template selects at most one bin per SFT.
The optional Numba kernel accelerates range accumulation; the same code
runs without Numba as a portable reference.

By default `guard_crossings=True` excludes an SFT for a template if its
track would leave that SFT's owning frequency band during the transform.
This applies to the global outer edges too. It protects against reuse of
the same time interval at different resolutions when a track crosses a
band boundary, at the cost of some exposure. With False, use only
midpoint membership; calibrate correlations and boundary behaviour.

For peak counts, each SFT has a scalar probability p_i and weight w_i.
For every template:
- count = sum(w_i * selected_i)
- mu = sum(w_i * p_i)
- variance = sum(w_i^2 * p_i * (1-p_i))
- CR = (count-mu)/sqrt(variance).

The independent, unweighted model is Poisson-binomial. The result returns
the count, mean, variance, actual number of contributing SFTs and CR.
Cells with zero model variance have NaN CR. Mask them in candidate selection.

An optional full-power mode uses `mode="power"` for all bands, with no p0:
it sums normalized powers instead of peak indicators and assumes unit-mean
exponential powers (mean=sum(w_i), variance=sum(w_i^2)). All modes
accept externally supplied nonnegative scalar/per-SFT weights; do not
choose them using on-source power. Frequency-dependent weights *within*
a band are not yet implemented.

These are independent-noise variances. Hann-windowed overlapping SFTs
are correlated. Nearby PSDs and empirical probabilities introduce
additional dependencies. The simple analytical local-maximum probability
assumes independent exponential frequency bins and is not exact for
Hann-windowed data. Use off-source calibration, including search-wide
maxima and tails, before interpreting CR as significance. The default
empirical p0 is a convenience, not an independent calibration.

## Grid and compatibility

`make_grid` produces a conservative uniform x0/k grid based on the
narrowest transformed FFT-bin width of the supplied resolutions and the
maximum distance from epoch to an SFT midpoint. This preserves local
frequency resolution but may oversample; it raises an error if the grid
exceeds max_cells. It is not an optimized nonuniform template bank.
Explicit increasing template-centre grids can also be supplied.

With a single resolution this becomes a fixed-resolution template-centre
search. It is not necessarily numerically identical to
`LongT_GENERALIZED_fasthough_nonuni`, which bins peak intercepts into
Hough pixels. Existing GFH functions and candidate table conventions are
unchanged. This prototype returns its own centre-grid results and does
not directly feed the legacy 17-row candidate format or BinaryGFH workflow.
The first implementation supports inspirals (n > 1, k >= 0), not spin-down
or logarithmic n=1 models.

## Validation

```bash
python -m pytest -q -s tests/test_variable_gfh.py
# Or, without pytest:
python -m unittest discover -s tests -p test_variable_gfh.py -v
```

Tests compare all count and null-statistic maps against independent
direct track evaluation for peak and power modes, check guard-bin and
crossing conventions, test a simulated signal and check the CR noise
distribution. The Hann-overlap test is a diagnostic with broad bounds,
not certification of false-alarm calibration.

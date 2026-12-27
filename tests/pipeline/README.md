# Pipeline validation

Run `python -m pytest` for the unit, integration, and search-level tests.
For a short pipeline-only report run `python -m pytest -q tests/pipeline`.
Run the detailed regression suites separately when debugging:

    python -m pytest tests/test_*.py
    python -m pytest tests/integration/

The original unit regressions and release workflow remain available. CI runs the complete default set. For a clean short report, use `python -m pytest -q`.

## Three searches with native SFDB input

Run `python -m pytest -q -k 'binary_gfh or doppler'`. The PBH and Doppler
tests open full H1 records read-only under ~/Desktop/sfdbs/O4/H. Set
PYHOUGH_SFDB_DIR to a file or a single H1 directory to require local input.
An absent default input uses a temporary SFDB. Set PYHOUGH_SFDB_DIR=synthetic
to force this behavior. Zero records are skipped and GPS gaps retained.

PBH replaces each live master FFT once with Gaussian noise, then uses
change_fft_length_longpsd with white_noise=False, 4 s disjoint running-median spectra,
and the nearest eight reference blocks. The original SFDB is read-only.
It keeps 314 s of 0.5 s FFTs and gates the waveform before evaluating any
unused FFT past the end of the search. CW uses the native TFFT and df, the
header velocities in units of c, and sub_whitenoise in the 138-142 Hz band.
It searches up to 256 live records over 128 native FFT lengths, requiring
at least 32. Its spin-down is -6/(128*TFFT**2) Hz/s. The fallback uses
a 1024 s record for PBH and the 64 s CW fixture with analytic velocities.
These tests exercise the search functions directly, without CLI plotting.

## Other cases and synthetic fixtures

The tests look for local SFDB09 files under ~/Desktop/sfdbs/O4/H and
~/Desktop/sfdbs, or within `PYHOUGH_SFDB_DIR` (which can also point to a file).
They read a local header and its SPS if available. Original detector records are
never modified. To make the duration, sampling and noise levels reproducible,
the tests write real-format temporary SFDB09 files using Gaussian strain Fourier
coefficients, the sub_whitenoise normalization, and a fixed nominal one-sided
ASD sqrt(2)*7.94e-24 strain/sqrt(Hz). If a suitable local SPS covers the search
band, the CW fixture uses its spectral shape scaled to the fixed ASD; otherwise
it estimates a stored SPS using the running median (21 bins, divided by ln(2)
in power). Synthetic data use a fixed GPS epoch unless a local header is available.

The short FFT and long PSD tests use the running median by default.
The MATLAB AR estimator remains optional and the existing fixed AR regression
references explicitly select it.
A noise-only check also exercises its white-noise replacement option.
The CW tests use the reader's stored SPS with the full-FFT injection convention
in run_cw_injection (including the actual H1 antenna and polarization response).
No external ephemerides are needed: the Doppler test includes an analytic,
physically sized orbital-plus-sidereal projected velocity. It does not validate
the ephemeris loader. These tests use underlying production routines, not the
CLI runners (which require local data and may plot).

## Candidate selection and additional recovery cases

GFH recovery tests use select_cands_2d with candidates_per_patch=4 and
min_sep=2. Suppression applies within each patch. The production
run_tcw_injection selector is unchanged. The 2D selector supports log(f)
for n=1 and power-law coordinates for the other indices.
FH searches and run_cw_injection use hfdf_peak, translated from MATLAB,
on raw number-count maps. The candidate quota is floor(0.01*Npixels)
(minimum one), capped at the number of frequency columns for FH. FH mode 2
can also return a separated secondary peak. FH candidate CR uses the
local median and MAD of per-frequency maxima, while the analytical CR
is also reported for comparison. Retain CR > 5 and call coin_inj_cand.
A zero robust MAD does not define a finite CR and cannot pass the cut.
The reports give grid dimensions and candidate counts. Fractions describe occupancy,
not the probability of a noise-only map containing a false detection.
For n=1 use x=log(f). The five noise cases check the unselected statistics.

The equal-mass 3.5PN test uses provider_cbc (constant intrinsic amplitude)
and solves for the epoch giving 71 Hz at the start. Coincidence compares
the physical chirp mass and the PN midpoint frequency with a Newtonian GFH.
The heterodyne case injects fdot=-0.002 Hz/s, h0=6.4e-24. It reports the raw drift search
in 4 s FFTs, corrects each 8 s block and searches for a stationary
residual using FH. The allowed residual is one fdot bin.

## Acceptance criteria

- Every injected case: peak threshold 2.5; selected CR > 5; coincidence distance
  <= 3 grid bins using the existing coincidence routine. No search restricted
  to the true pixel and no high peak threshold to isolate a signal.
- Noise only: exponential ratio mean/std close to 1; standardized FH number
  counts and GFH CR mean close to 0, std close to 1; empirical KS distance
  bounds for Exp(1)/N(0,1). These are distributional checks, not p-values:
  nearby pixels are correlated and FH number counts are discrete.
- n=1,3,5,7: duration 2000 s; TFFT=4 s, f_start=130.13 Hz, initial
  fdot=-0.006 Hz/s, physical h0=3.2e-23 for n=1,5 and 1.6e-23 for n=3,7.
- n=11/3: duration 314 s; TFFT=0.5 s, Mc=0.09 Msun, f_start=71 Hz,
  physical h0=4.8e-23; native nonuniform k-grid.
- CW: duration 8192 s; TFFT=64 s; f_start=140.003 Hz, physical h0=6.4e-24;
  monochromatic, linear spin-down, and the synthetic Doppler fallback only.

The two spin-down amplitudes were doubled relative to the weak injection suite. Individual
realizations may fail CR > 5. Such misses are reported and fail the test.
The raw 4 s FH is a diagnostic of a weak signal. The 8 s corrected FH must
pass CR and coincidence cuts, including a one-bin residual fdot check.
The default synthetic run can fail CI. This is a single-realization check,
not a sensitivity measurement. Read the colored summary for
the injected/recovered parameters at the common reference epoch, CR and
coincidence distance.

The new analytical unit checks compare a physical on-bin strain to its
FFT amplitude, local-maximum selection probability and expected CR using
a noncentral chi-square distribution. They also check the long PSD
normalization and disjoint-reference property.

## MATLAB translation regressions

Run `python -m pytest -v tests/test_matlab_estimators.py`. These check
one- and two-direction AR estimation, physical ASD normalization, a vetoed
spike, the restart arithmetic, FH crop and primary/secondary candidates,
and the undefined-CR case. The MATLAB default-variable typo is corrected
so twoway_flag=0 selects the reverse pass only. FH uses physical fdot grids
directly, so a separate correct_sampling step is unnecessary.

A same-FFT AR PSD is statistically coupled to the FFT power. In particular,
the supplied AR estimator can produce heavier tails than Exp(1) at short
TFFT. We keep the original Exp(1) checks and report each of the three estimators
independently. A weak injection can also miss the robust FH CR cut
even when its analytical CR is above 5. Such misses remain failures.

## Fixed numerical references

    python -m pytest -q tests/test_numerical_regression.py tests/pipeline/test_pipeline.py -k numerical_regression

Four unit cases cover complex FFT coefficients, physical AR PSD, projected
PSD with equalized power and peakmap, and log-frequency 2D selection.
Eight legacy AR recovery cases use the same search helpers as the data-dependent
tests. They always write temporary Gaussian SFDBs with fixed epochs and
seeds, ignoring PYHOUGH_SFDB_DIR and any local detector files.

* Spin-down cases use GPS 1368979913 and seed 42. The n=3 case reproduces
  the former strip-selection miss.
* The two PBH cases use GPS 1370000000 and master noise seed 102.
* Mono and linear CW cases use GPS 1370000000 and seed 43.

These values record the behavior of this implementation. The analytical
tests separately check the physics. Counts and peak indices must match
exactly. Recovery floats use relative tolerance 1e-8 and zero absolute
tolerance, including very small k values. If a reference changes, compare
the input, power, peakmap and candidate stages before accepting new values.
A deliberate change to the method needs an independently reviewed baseline.

## Median baseline migration (replaces the legacy AR recovery references above)

Run the fixed-seed recovery tests serially, recording proposed values outside
 the repository:

    PYHOUGH_RECORD_MEDIAN=/tmp/pyhough-median-references.json python -m pytest -v -s tests/pipeline/test_pipeline.py -k numerical_regression

Recording mode reports skips, not regression passes. Review all eight entries
and the recovery diagnostics, then explicitly install the approved baseline:

    cp /tmp/pyhough-median-references.json tests/pipeline/median_references.json
    python -m pytest -v

Normal tests fail if the baseline is missing and never rewrite it. Optional
AR unit checks retain their existing reference values. The independent median
LongPSD test checks projected PSD and equalized power without recording values.

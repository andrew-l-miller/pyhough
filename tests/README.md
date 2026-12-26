# Scientific regression tests

Run from the repository root:

```bash
python -m pip install -e . pytest pytest-cov
python -m pytest -ra
python -m pytest -ra --cov=pyhough --cov-report=term-missing
```

The tests use seeded random inputs, small arrays, analytic references and the
installed package. No detector data downloads or ephemeris files are needed.
The GitHub Actions workflow runs them on pull requests, pushes to main, and
manual dispatches, with Python 3.9 and 3.12. The initial local verification
used Python 3.12 (Linux); the other matrix entry must be verified in CI.

## Coverage of scientific behavior

- Physics and waveform generation: reference epochs, power-law tracks,
  braking indices, mass conversions and PN frequency coefficients.
- Injection providers and SFT operations: amplitudes, phase integration,
  noise, Doppler effects, FFT windows, heterodyning and band selection.
- Peakmaps: local maxima, thresholds, analytic and empirical peak
  probabilities, simulated noise and Doppler correction.
- Frequency-Hough and Generalized Frequency-Hough: uniform/nonuniform
  grids, analytic tracks, direct-loop counting/statistics references,
  time and frequency edges, and candidate selection/coincidence.
- Integration: injections into synthetic complex noisy SFTs, CW and
  power-law recovery, PBH chirp recovery with CR and coincidence,
  PN-track recovery with quasi-Newtonian templates, background CR
  calibration and peak-selection response versus injection amplitude.

These are lightweight synthetic checks, not an end-to-end validation of
detector-strain calibration, real SFDB conventions, antenna patterns with
external ephemerides, or an astrophysical sensitivity/VT campaign.
PN-track tests use the current simulator's amplitude convention and
do not validate PN amplitudes. Larger real-data and multi-detector
validation can be added separately.

## Six scientific fixes and gap policy

The regression suite now validates consistent nonuniform GFH binning and
background statistics, including an optional actual-frequency-vector input
and vetoed SFTs (zero probability); the corrected 1PN coefficient; physical
positive inspiral k returned by all four candidate selectors; the transient
runner's statistics API; correct median-noise normalization, absolute band
frequency axes and heterodyne sampling; and legacy Hough timestamp and
frequency endpoints.

All-zero FFTs represent gaps or vetoed data. They retain zero SFT, noise and
normalized-power columns, even when synthetic noise is enabled. Injections
into live SFTs still use the existing amplitude convention. A separate test
checks a valid FFT following a gap. The transient runner counts opportunities
in the actual eligible frequency bins; gaps have no peaks and p0=0.
Zero-variance CR bins are set to zero for the legacy candidate selector.
The optional actual-frequency-vector input is backward compatible; if
omitted, background statistics use the inclusive band grid as before.

The intent is to preserve the public positive physical k for inspirals; the
internal sign flip in the Hough transform and its statistics remains.
For non-grid-aligned upper frequency bounds, the nonuniform map now follows
the inclusive aligned grid used by the statistics functions.

## Remaining known failures

Strict xfail remains for the following unresolved behaviors, outside the
six fixes: odd-length Bartlett/Hanning windows; nonuniform n=1 logarithmic
GFH recovery; import-time side effects of the example injection runners;
the proposed spin-down interpretation of the reference-epoch helper;
single-peak scalar squeezing and spectrogram axis order; and nonpositive
time to merger in the PN simulator.

An unexpected pass is a failure, so fixed issues cannot silently remain
marked. For debugging, use e.g.:

```bash
python -m pytest tests/test_gfh.py -k nonuniform_exponential --runxfail -vv
```

Fix each remaining behavior separately and remove its relevant xfail marker.
The regression suite does not establish real-data detector-strain or CR
calibration; full-run injection and real data tests remain important.
No release version or publishing workflow has been changed.

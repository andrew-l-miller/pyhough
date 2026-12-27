# Scientific regression tests

Run from the repository root:

```bash
python -m pip install -e . pytest pytest-cov
python -m pytest -ra
python -m pytest --scientific-report -ra
python -m pytest -ra --cov=pyhough --cov-report=term-missing
```

## Detailed scientific output

Use `python -m pytest --scientific-report -ra` to show the number of collected
cases per file (including parametrizations), every test name and pass/fail
status, and a scientific diagnostics section for the integration tests.
For the integration tests alone:

```bash
python -m pytest tests/integration/ --scientific-report -ra
```

The report prints the actual injection parameters, synthetic noise convention,
FFT settings, thresholds, reference epoch, expected/recovered parameters, number
counts and, where appropriate, critical ratio (CR) and coincidence distance.
The binary test also reports expected and recovered coalescence times.
For the power-law recovery tests, optional report-only CR diagnostics use
the map of all frequency-time opportunities and a pooled empirical peak
probability (including injected peaks), with global candidate selection
and the existing coincidence routine. They are not new acceptance criteria
or a calibrated noise-only significance. Other integration tests report
only quantities relevant to the test (e.g. noise-only CR mean/std or
fraction of selected peaks). The PN track tests are not strain injections.

The numerical amplitude A0 in these synthetic SFT tests is in synthetic
waveform units, not calibrated detector strain h0. Noise is independent
complex Gaussian with mean squared magnitude 1 per SFT bin, unless the
test explicitly uses noise-free tracks or exponential power.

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

## Scope and limitations

All previously marked expected failures were resolved. The regression suite
does not establish real-data detector-strain or CR calibration; full-run
injection and real-data tests remain important.


## External MATLAB/PyHough BinaryGFH-v2 equivalence

Keep real-data MAT fixtures outside Git. The standalone script runs against
the same corrected PBH search's MATLAB peakmap (H_pm), Hough map (H_hm),
and optionally master SFDB reference exports:

```bash
python tests/compare_matlab_reference.py H_pm.mat H_hm.mat \
    --sfdb-reference SFDB_reference.mat
```

Add one --sfdb-reference per master, and --require-full-sfdb when all masters
are available. A partial run reports its coverage and checks downstream
stages using the supplied MATLAB peakmap. A full run passes the independently
rebuilt peakmap to PyHough's GFH and candidate selection. Science flags are
shared inputs, not an independent test of data-quality vetoes.

Each SFDB reference MAT file must contain master_sft, master_piahead,
ref_sft, ref_sps, ref_headers, TFFT, freq_band and icwhite; the reference
short FFTs and ASDs must be from before band extraction or injection.
This regression uses MATLAB method A (AR), 50% overlap, positive peak
threshold (default 2.5), and one-sided band-edge maxima. It checks the
sqrt(2) FFT normalization convention explicitly. It is not a strain-injection
amplitude or multi-detector science-veto validation.

For opt-in pytest integration:

```bash
PYHOUGH_MATLAB_PM=/path/H_pm.mat PYHOUGH_MATLAB_HM=/path/H_hm.mat \
PYHOUGH_MATLAB_SFDB=/path/SFDB_reference.mat \
python -m pytest -q -s tests/test_matlab_reference_files.py
```

Use the OS path separator between multiple SFDB reference paths (colon on
macOS/Linux), and PYHOUGH_MATLAB_REQUIRE_FULL=1 to require full coverage.
Without environment variables the test is skipped, so normal CI is unchanged.
A strict mismatch returns a nonzero exit code; diagnostics never suppress
failures. Actual eligible FFT frequencies are used for the background rather
than the nominal template-grid samples.


### Physical Newtonian PBH reference injection
Run MATLAB's ex_pbh_matlab_injection_reference (requires its reference export
patch) and use the resulting injected H_pm/H_hm files, the original noise-only
master SFDB reference files, and both PBH_injection_*.mat snapshots.
Specify --injection-reference once per snapshot, in addition to the matching
--sfdb-reference arguments. The same regression checks short noise FFTs,
then independently renders each in-search injected band with physical h0,
the absolute search reference epoch, the MATLAB phase convention, and its
explicit SFDB strain scaling. Snapshot comparisons verify intermediate traces.
The test does not use MATLAB's injected SFT as Python input.
Use PYHOUGH_MATLAB_INJECTION (OS path-separated snapshots) for pytest.

This compatibility path is limited to ungated Newtonian PBHs, method A,
and the historical downsampled MATLAB convention (including no PBH Doppler
phase). Existing production provider defaults are unchanged pending real
fixture validation; PN/gating and general injection conventions are not tested.

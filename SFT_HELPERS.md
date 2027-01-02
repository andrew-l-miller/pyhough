# Reading and preparing SFTs

The SFT reading and array helpers in `pyhough.sfts` are independent of
GWOSC and hardware injections. They work with compatible LALSuite SFTs
from any single detector.
LALSuite is needed for reading SFTs and detector states, but not for
masking or trimming NumPy arrays.

## Obtain public GWOSC SFTs

```python
from pyhough import sfts

science_segments, usable, day_dirs = sfts.prepare_sfts(
    "O3a", "L1", gps_start, n_days,
    source="release", release_url=release_url,
    selection="hardware_injection", sft_duration=1800,
    start_freq=145, band=1, outdir=outdir, cache_dir=cache_dir,
)
```

This convenience function delegates to GWOSC-CW. Use `source="release"` to
reuse local files or fetch a compatible release, `source="frames"` to make
SFTs from downloaded strain, or `source="local"` to require already
completed SFTs and cached segments without network access. Frame
production needs the LALSuite MakeSFTs executable on PATH.

The default selection is all science data; the hardware injection tutorial
explicitly selects injection-on data. Use `selection="no_hardware_injection"`
for injection-off data. The function returns the science mask, selected
mask and validated day directories. The summary can be suppressed with
`verbose=False` (GWOSC-CW may still report its own progress).
The source choice does not change the SFT settings.

## Read spectra and detector velocities

```python
from pyhough import sfts

# Only spectra and the time/frequency coordinates; no ephemerides needed.
times, freqs, spectra = sfts.read_sfts(day_dirs, "L1", 1800)

# For any GPS evaluation times, even without SFTs:
velocities = sfts.detector_velocities(times, "L1")

# Convenience wrapper used by the hardware injection tutorial:
times, freqs, spectra, velocities = sfts.load_sfts(day_dirs, "L1", 1800)
```

Each directory must contain SFTs from the same detector, with a common
frequency grid and no overlapping SFTs. Returned times are GPS midpoints,
sorted, with frequencies in Hz and spectra of shape (time, frequency)
in complex128 (avoiding underflow when squaring strain-sized numbers).
`read_sfts` also supports one SFT; `load_sfts` retains the original
minimum of two. Velocities have shape (time, 3) in units of c in the
SSB equatorial Cartesian frame.

`detector_velocities` accepts irregular or unsorted GPS times, retains
their order, and accepts precise `lal.LIGOTimeGPS` objects. Pass
`time_offset=TFFT/2` only when the input times are SFT *start* times;
midpoints should use the default zero offset. The same DE405 Earth/Sun
files and LAL detector-state calculation are used. Both velocity APIs
accept `ephem_dir` for nonstandard ephemeris locations.
The convenience loader retains the exact SFT epochs until LAL applies
the midpoint offset. The legacy PyFstat velocity helper in `inject.py`
is unchanged.

## Select valid data and frequency bins

```python
science = sfts.science_mask(times, 1800, science_segments)

freqs_trim, spectra_trim, noise_trim = sfts.trim_band_edges(
    freqs, spectra, noise, median_width=101,
)
good = sfts.valid_sft_mask(spectra_trim, noise_trim)

# Or use the convenience wrapper, as in the tutorial:
times, freqs, spectra, velocities, noise = sfts.trim_sfts(
    times, freqs, spectra, velocities, noise, median_width=101,
)
```

`science_mask` uses full SFT containment, not just the midpoint.
The `noise` array must have the same (time, frequency) shape as spectra.
`trim_band_edges` drops half the median width on each side, without
removing any time rows. `valid_sft_mask` checks finite spectra and finite,
strictly positive noise in every retained bin. You can combine this
mask with other quality selections and apply it to any time-aligned
arrays. The wrapper performs those two operations in order and
requires at least two valid SFTs. It does not veto glitches.

## Track calculations

```python
from pyhough import physics, pm
source_track = physics.cw_frequency(times, f0, fdot, t0)
detector_track = pm.apply_doppler(source_track, sky, velocities.T)
```

The intrinsic linear frequency evolution and first-order Doppler shift
are general helpers. Here `sky` is a Cartesian unit vector and the
Doppler helper uses velocities of shape (3, time), like `remove_doppler`.

## Verify with LALSuite

The unit tests use mock SFTs and LAL detector states to exercise the
array handling, timestamp precision, sorting and mask logic. To
also compare against the original LALSuite
`GetMultiDetectorStatesFromMultiSFTs` call, set
`PYHOUGH_SFT_TEST_DIR` to a directory of at least two SFTs (default L1,
1800 seconds). Optionally set `PYHOUGH_SFT_TEST_DETECTOR`,
`PYHOUGH_SFT_TEST_DURATION` and `PYHOUGH_SFT_EPHEM_DIR`.

```bash
PYHOUGH_SFT_TEST_DIR=/path/to/day python -m unittest discover -s tests -p 'test_hardware_sft_helpers.py' -v
```

The test compares times, velocities, frequency grids and coefficients,
without regenerating or downloading any SFT.

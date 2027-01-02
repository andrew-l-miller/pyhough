"""Read and prepare narrowband LALSuite SFTs for a coherent time grid per SFT."""

from pathlib import Path
import sys

import numpy as np


def prepare_sfts(run, detector, gps_start, n_days, *, source, outdir,
                 cache_dir="segments/.gwosc-cache", selection="science",
                 sft_duration=1800, start_freq=145.0, band=1.0,
                 release_url=None, offline_segments=False, verbose=True):
    """Obtain validated daily GWOSC SFTs from a release, frames, or local files.

    source="release" reuses local data or fetches a compatible SFT archive
    (release_url is required). source="frames" downloads public strain and
    makes the missing SFTs; it requires lalpulsar_MakeSFTs on PATH.
    source="local" requires existing SFTs and cached flags, without network
    access. offline_segments also requires cached flags in frames mode.

    selection is "science" (all DATA), "hardware_injection" (injections on)
    or "no_hardware_injection" (injections off). Use distinct output
    directories for incompatible data selections or generation settings.

    Returns (science_segments, usable_segments, day_dirs), with half-open
    GPS intervals and validated, chronological daily SFT directories.
    The optional summary reports usable seconds before SFT rounding and
    counts SFT files (not necessarily individual Fourier transforms).
    This is a convenience wrapper; GWOSC-CW performs all data preparation.
    """
    if source not in ("release", "frames", "local"):
        raise ValueError("Choose release, frames, or local")
    settings = dict(
        run=run, detector=detector, gps_start=gps_start, n_days=n_days,
        selection=selection, sft_duration=sft_duration,
        start_freq=start_freq, band=band, outdir=outdir, cache_dir=cache_dir,
    )
    if source == "release":
        if release_url is None:
            raise ValueError("release_url is required for release mode")
        from gwosc_cw.sft_release import prepare_sfts_from_release
        science, usable, day_dirs = prepare_sfts_from_release(
            **settings, release_url=release_url,
        )
    else:
        if source == "frames":
            import shutil
            if shutil.which("lalpulsar_MakeSFTs") is None:
                raise RuntimeError(
                    "Frame production requires lalpulsar_MakeSFTs on PATH. "
                    "Use release mode or install LALSuite in a Conda/IGWN environment."
                )
        from gwosc_cw.segments import resolve_analysis_segments
        from gwosc_cw.sfts import prepare_sfts_from_downloads

        offline = source == "local" or offline_segments
        science, usable = resolve_analysis_segments(
            run, detector, gps_start, gps_start + n_days * 86400,
            selection=selection, cache_dir=cache_dir, offline=offline,
        )
        day_dirs = prepare_sfts_from_downloads(
            **settings, usable_segments=usable, offline=offline,
            download_missing=(source == "frames"),
        )
    if verbose:
        print(f"Usable time: {sum(b-a for a, b in usable)/86400:.3f} of {n_days} days")
        print("SFT files:", sum(len(list(d.glob("*.sft"))) for d in day_dirs))
    return science, usable, day_dirs


def _load_ephemerides(ephem_dir):
    import lalpulsar

    directory = Path(ephem_dir) if ephem_dir is not None else Path(sys.prefix)/"share"/"lalpulsar"
    earth, sun = (directory/name for name in
                  ("earth00-40-DE405.dat.gz", "sun00-40-DE405.dat.gz"))
    # Conda normally stores both files in share/lalpulsar. The pip data
    # package stores Earth and Sun separately, so resolve them independently.
    if ephem_dir is None and not (earth.is_file() and sun.is_file()):
        try:
            from solar_system_ephemerides import body_ephemeris_path
        except ImportError:
            # Retain LAL's native lookup (e.g. LAL_DATA_PATH).
            earth, sun = earth.name, sun.name
        else:
            earth_path = Path(body_ephemeris_path("earth", "DE405"))
            sun_path = Path(body_ephemeris_path("sun", "DE405"))
            if (earth_path.name == earth.name and sun_path.name == sun.name
                    and earth_path.is_file() and sun_path.is_file()):
                earth, sun = earth_path.resolve(), sun_path.resolve()
            else:
                earth, sun = earth.name, sun.name
    return lalpulsar.InitBarycenter(str(earth), str(sun))


def detector_velocities(times, detector, *, ephem_dir=None, time_offset=0.0):
    """Calculate detector velocities at arbitrary GPS times, in units of c.

    Accept a sequence of GPS seconds (or lal.LIGOTimeGPS objects). Return
    an (N, 3) array in the SSB equatorial Cartesian frame, in input order.
    time_offset is in seconds; leave it zero for actual evaluation times.
    Neither SFT files nor a regular grid are required.
    """
    import lal
    import lalpulsar

    times = list(times)
    if not np.isfinite(time_offset) or not all(np.isfinite(float(t)) for t in times):
        raise ValueError("GPS times and time offset must be finite")
    if not times:
        return np.empty((0, 3), dtype=float)
    timestamps = lalpulsar.CreateTimestampVector(len(times))
    for i, t in enumerate(times):
        timestamps.data[i] = (lal.LIGOTimeGPS(t.gpsSeconds, t.gpsNanoSeconds)
                              if hasattr(t, "gpsSeconds") else lal.LIGOTimeGPS(float(t)))
    site = lalpulsar.GetSiteInfo(detector)
    ephemerides = _load_ephemerides(ephem_dir)
    states = lalpulsar.GetDetectorStates(timestamps, site, ephemerides, time_offset)
    if states.length != len(times):
        raise ValueError("Unexpected number of detector states")
    velocities = np.empty((len(times), 3))
    for i, t in enumerate(times):
        state = states.data[i]
        if abs(float(state.tGPS) - (float(t) + time_offset)) >= 1e-5:
            raise ValueError("Detector state evaluated at the wrong GPS time")
        velocities[i] = state.vDetector.data
    return velocities


def _read_sfts(day_dirs, detector, sft_duration, min_sfts):
    import lal
    import lalpulsar

    if not np.isfinite(sft_duration) or sft_duration <= 0:
        raise ValueError("SFT duration must be positive")
    times, spectra, epochs = [], [], []
    freqs = None
    for day_dir in day_dirs:
        path = Path(day_dir).expanduser().resolve()
        if not any(path.glob("*.sft")):
            raise FileNotFoundError(f"No SFTs in {path}")
        catalog = lalpulsar.SFTdataFind(str(path/"*.sft"), None)
        multi = lalpulsar.LoadMultiSFTs(catalog, -1, -1)
        if multi.length != 1:
            raise ValueError("Expected SFTs from one detector")
        rows = multi.data[0]
        for i in range(rows.length):
            sft = rows.data[i]
            midpoint = float(sft.epoch) + sft_duration/2
            # Strain is tiny; complex64 squaring can underflow.
            values = np.array(sft.data.data, dtype=np.complex128)
            grid = sft.f0 + np.arange(values.size)*sft.deltaF
            if freqs is None:
                freqs = grid
            np.testing.assert_allclose(grid, freqs, rtol=0, atol=1e-10)
            if sft.name[:2] != detector or not np.isclose(
                    sft.deltaF, 1/sft_duration, rtol=1e-12, atol=0):
                raise ValueError("Wrong SFT detector or duration")
            times.append(midpoint)
            spectra.append(values)
            epochs.append(lal.LIGOTimeGPS(sft.epoch.gpsSeconds, sft.epoch.gpsNanoSeconds))

    order = np.argsort(times)
    times = np.asarray(times, dtype=float)[order]
    if len(times) < min_sfts or np.any(np.diff(times) < sft_duration):
        raise ValueError(f"Need at least {min_sfts} non-overlapping SFTs")
    return times, freqs, np.asarray(spectra)[order], [epochs[i] for i in order]


def read_sfts(day_dirs, detector, sft_duration):
    """Read SFTs without ephemerides or detector-state calculation.

    Return GPS midpoints, common frequency grid and complex128 spectra
    (time, frequency), sorted by midpoint. Accept a single SFT as well
    as multiple non-overlapping SFTs. Each supplied directory must
    contain SFTs from the requested detector on the same frequency grid.
    """
    times, freqs, spectra, _ = _read_sfts(day_dirs, detector, sft_duration, 1)
    return times, freqs, spectra


def load_sfts(day_dirs, detector, sft_duration, *, ephem_dir=None):
    """Convenience reader with velocities evaluated at SFT midpoints.

    Return (times, freqs, spectra, velocities), as before. Retain exact
    LAL GPS epochs until the detector-state calculation, applying half
    the SFT duration as the LAL offset (not a rounded float midpoint).
    At least two non-overlapping SFTs are required.
    """
    times, freqs, spectra, epochs = _read_sfts(day_dirs, detector, sft_duration, 2)
    velocities = detector_velocities(
        epochs, detector, ephem_dir=ephem_dir, time_offset=sft_duration/2)
    return times, freqs, spectra, velocities


def science_mask(times, sft_duration, science_segments):
    """Keep SFTs fully contained in a supplied science segment.

    Times are GPS midpoints (not start times). A midpoint inside a
    segment is insufficient if either end of the SFT crosses a gap.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or not np.isfinite(sft_duration) or sft_duration <= 0:
        raise ValueError("Need finite one-dimensional times and positive SFT duration")
    intervals = sorted(science_segments)
    if not intervals:
        return np.zeros(times.shape, dtype=bool)
    starts, ends = np.asarray(intervals, dtype=float).T
    if not np.all(np.isfinite([starts, ends])) or np.any(ends <= starts):
        raise ValueError("Invalid science segment boundaries")
    # The largest end among segments starting before the SFT gives the
    # same answer as testing containment against each segment individually.
    idx = np.searchsorted(starts, times - sft_duration/2, side="right") - 1
    return (idx >= 0) & (times + sft_duration/2 <= np.maximum.accumulate(ends)[idx])


def trim_band_edges(freqs, spectra, noise, median_width):
    """Remove half the running-median window from each frequency edge.

    Arrays are (time, frequency). Return (freqs, spectra, noise) with
    all time rows unchanged; width one leaves the band unchanged.
    """
    freqs, spectra, noise = map(np.asarray, (freqs, spectra, noise))
    if (freqs.ndim != 1 or spectra.ndim != 2 or
            spectra.shape[1] != len(freqs) or noise.shape != spectra.shape):
        raise ValueError("Inconsistent frequency array shapes")
    if not isinstance(median_width, (int, np.integer)) or not 1 <= median_width <= len(freqs) or median_width % 2 == 0:
        raise ValueError("Median width must be positive, odd and no larger than the band")
    half = median_width//2
    inside = slice(half, -half if half else None)
    return freqs[inside], spectra[:, inside], noise[:, inside]


def valid_sft_mask(spectra, noise):
    """Return one Boolean per SFT with finite coefficients and positive finite noise.

    No frequency trimming, glitch veto or minimum number of valid rows.
    """
    spectra, noise = map(np.asarray, (spectra, noise))
    if spectra.ndim != 2 or spectra.shape != noise.shape or not spectra.shape[1]:
        raise ValueError("Expected matching nonempty frequency axes")
    return (np.isfinite(spectra).all(axis=1) & np.isfinite(noise).all(axis=1)
            & (noise > 0).all(axis=1))


def trim_sfts(times, freqs, spectra, velocities, noise, median_width):
    """Convenience wrapper: trim median-window edges and filter invalid rows.

    Return (times, freqs, spectra, velocities, noise), preserving alignment.
    As before, require at least two valid SFTs. No glitch veto is applied.
    """
    times, freqs, spectra, velocities, noise = map(
        np.asarray, (times, freqs, spectra, velocities, noise))
    if (times.ndim != 1 or freqs.ndim != 1 or
            spectra.shape != (len(times), len(freqs)) or noise.shape != spectra.shape or
            velocities.shape != (len(times), 3)):
        raise ValueError("Inconsistent SFT array shapes")
    freqs, spectra, noise = trim_band_edges(freqs, spectra, noise, median_width)
    good = valid_sft_mask(spectra, noise)
    if good.sum() < 2:
        raise ValueError("Need at least two good SFTs")
    return times[good], freqs, spectra[good], velocities[good], noise[good]

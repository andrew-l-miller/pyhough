# PyHough

[![DOI](https://zenodo.org/badge/753611572.svg)](https://doi.org/10.5281/zenodo.15512454)
[![PyPI version](https://badge.fury.io/py/pyhough.svg)](https://pypi.org/project/pyhough/)
![License](https://img.shields.io/github/license/andrew-l-miller/pyhough)

**PyHough is a Python package for finding long-lasting gravitational waves in noisy detector data.** It implements the Frequency-Hough (FH) and Generalized Frequency-Hough (GFH) transforms, along with tools to simulate signals, process detector data, build searches and study their performance.

Unlike the short signals produced by many merging black holes, a continuous gravitational wave (CW) or a long-duration transient CW can be present for hours, days or much longer. It may be too weak to see in any single observation, but its frequency changes in a predictable way. We can look for evidence of that same signal across many observations.

## Get started

Install PyHough using Python 3.9 or later:

```bash
python -m pip install pyhough
```

If you are new to gravitational-wave data analysis, start with the short example below, then work through the tutorials. You do not need real gravitational-wave data to begin.

### Tutorials and documentation

#### Continuous-wave (CW) tutorials

| Tutorial | What you will learn |
| --- | --- |
| [Find a continuous wave in noise](docs/example.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/docs/example.ipynb)) | Start with a simulated signal, make a peakmap, build a Hough map and recover its frequency and spin-down. |
| [Frequency-Hough tutorial](tutorials/hough_tutorial.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/tutorials/hough_tutorial.ipynb)) | Search for a signal from a rotating neutron star, correct for detector motion and understand why the assumed sky position matters. |
| [Doppler correction tutorial](tutorials/doppler_correction_tutorial.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/tutorials/doppler_correction_tutorial.ipynb)) | See how the Earth's motion shifts a CW signal and how the assumed sky position changes the corrected peakmap. |
| [Recover a CW hardware injection](tutorials/cw_hardware_injection_tutorial.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/tutorials/cw_hardware_injection_tutorial.ipynb)) | Recover Pulsar 6 in real Livingston O3a data using the Frequency-Hough transform and compare correct and incorrect sky positions. |
| [Direct dark matter tutorial](tutorials/direct_dm_tutorial.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/tutorials/direct_dm_tutorial.ipynb)) | Understand how to search for nearly monochromatic signals produced by ultralight dark matter coupling to a gravitational-wave detector. |

#### Long-transient tutorials

| Tutorial | What you will learn |
| --- | --- |
| [Generalized Frequency-Hough tutorial](tutorials/gfh_tutorial.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/tutorials/gfh_tutorial.ipynb)) | Recover a primordial black hole inspiral and a transient neutron-star signal in simulated Gaussian noise, using the same main processing steps as the injection and search codes. |
| [Find GW170817 with the Generalized Frequency Hough](tutorials/gw170817_tutorial.ipynb) ([Colab](https://colab.research.google.com/github/andrew-l-miller/pyhough/blob/main/tutorials/gw170817_tutorial.ipynb)) | Search for inspiraling neutron-star binaries in real LIGO data, combine Hough maps from Hanford and Livingston using sensitivity weights, and recover the chirp mass and merger time. |

See also the [API documentation](docs/api.rst), [all tutorials](tutorials/) and the [Gravitational Wave Open Data Workshop continuous-wave tutorial](https://github.com/gw-odw/odw/blob/main/Extension_topics/Tuto_A.3_Continuous_Wave_Searches.ipynb), which uses PyHough.

The simulated FH, GFH and direct dark matter tutorials use the current PyHough API and require no external gravitational-wave data. Each demonstrates signal simulation, peakmap construction, candidate selection and parameter recovery. The GFH tutorial also demonstrates FFT shortening, PSD estimation and the accelerated Numba implementation.

The GW170817 tutorial searches 2,048 s of public LIGO data in the 30–60 Hz band without using the known event parameters to rank candidates. It also demonstrates off-source PSD estimation, detector coincidences, sensitivity-weighted Hough maps and comparison with real-noise background trials. The required data (approximately 120 MB) are downloaded automatically on the first run.

The hardware-injection tutorial uses 6,343 narrowband SFTs from Livingston O3a. By default it downloads the ready-made [SFT release](https://github.com/andrew-l-miller/pyhough/releases/tag/sfts-o3a-l1-v1) (about 100 MiB), so no raw strain downloads or SFT production are needed. You can also make your own SFTs with GWOSC-CW and LALSuite.

To run in Google Colab, open a Colab link in the table and run the installation cell before the analysis. It installs the published PyHough package from PyPI (plus `h5py` for GW170817 and the `sft` extra for the hardware-injection tutorial). The synthetic tutorials do not need to download detector data.

To run the notebooks locally, install Jupyter with `python -m pip install notebook`. The GW170817 tutorial also requires `h5py`, which can be installed with `python -m pip install h5py`. For the hardware-injection tutorial, install `python -m pip install "pyhough[sft]"` in a fresh Python environment, or use your existing Conda/IGWN environment with LALSuite installed. PyHough locates the DE405 Earth and Sun ephemerides in either installation layout. The installation cell is optional locally and leaves an existing environment unchanged by default.

## What kinds of signals can we search for?

| Source | How its frequency changes | Search method |
| --- | --- | --- |
| Rotating, non-axisymmetric neutron stars | Nearly constant frequency or a slow increase or decrease | FH |
| Newly born or otherwise rapidly evolving neutron stars | Frequency changes nonlinearly as the star loses rotational energy | GFH |
| Inspiraling compact binaries, including neutron-star binaries and planetary-mass primordial black hole (PBH) binaries | Frequency increases as the two objects spiral toward each other | GFH |
| Nearly monochromatic signals, such as some ultralight dark matter signals | Approximately constant frequency over a suitable observation time | Peak counting / FH |

The same methods can be applied to other signals with the appropriate frequency evolution. PyHough provides analysis tools, rather than a separate complete, validated production search for every possible source.

## How does a Hough search work?

A typical analysis has the following steps:

1. **Make a spectrogram.** Divide the data into short time intervals and Fourier transform each interval. A short Fourier transform (SFT) shows how much signal power is present at different frequencies. Put the SFTs side by side to see how the power changes with time.
2. **Normalize the power.** Estimate the noise level (power spectral density, or PSD), and divide out its frequency dependence. This produces equalized power, making it easier to compare different frequencies and times.
3. **Make a peakmap.** Retain frequency bins that are local maxima and exceed a chosen equalized-power threshold. The result is a sparse set of points in time and frequency. A threshold of 2.5 is commonly used in the injection and BinaryGFH search pipelines; some examples and low-level functions use other values.
4. **Correct for detector motion when necessary.** The Earth's motion changes the observed frequency through the Doppler effect. If we assume a sky position for a source, we can correct the peak frequencies for that motion.
5. **Let the peaks vote.** Each point is consistent with many possible frequency tracks. For every trial set of signal parameters, the Hough transform counts the peaks that agree with the corresponding track.
6. **Find and assess candidates.** A signal should cause an unusually large number of votes in a particular region of the parameter space. Rank candidates and check their consistency with the expected noise background, other detectors or a more detailed follow-up.

This is a **semicoherent** search: phase information is used within individual Fourier transforms, while the Hough map combines peak information across many transforms without requiring the phase to remain coherent over the whole observation. It is computationally efficient for exploring large parameter spaces, but generally gives up some sensitivity compared with fully coherent matched filtering.

### Frequency-Hough (FH)

For a signal whose frequency evolves approximately linearly,

$$
f(t)=f_0+\dot f\,(t-t_0),
$$

the FH searches over the reference frequency $f_0$ and its rate of change $\dot f$ (often called the spin-down for neutron stars). Every selected peak votes for the reference frequencies and spin-downs that could explain it. The resulting two-dimensional Hough map has frequency along one axis and spin-down along the other.

### Generalized Frequency-Hough (GFH)

Some sources change frequency too quickly for a straight line to describe their evolution. For many such signals, the frequency follows a power law, $\dot f=\pm k f^n$, where $k$ sets the rate of evolution and $n$ is the braking index or frequency-evolution exponent.

The GFH transforms frequency into a new coordinate, $x=f^{1-n}$ (or $x=\ln f$ for $n=1$), in which the power-law track is linear. It then counts peaks in this transformed space. The method is especially useful for spinning-down neutron stars and the leading-order, or Newtonian, inspiral of compact binaries ($n=11/3$).

PyHough includes both uniform and nonuniform transformed grids, conversions between chirp mass and the evolution coefficient, and tools for interpreting the Hough map in terms of physical parameters such as chirp mass and coalescence time.

## A minimal runnable example

The following example builds a simple time-frequency map in memory. We draw exponentially distributed random powers to represent idealized noise and add extra power along a line representing a drifting signal. We then use the FH to recover the line's parameters.

```python
import numpy as np
from pyhough import pm, hm

rng = np.random.default_rng(42)
TFFT = 4.0                                    # seconds
times = np.arange(64) * TFFT                  # seconds
freqs = 100 + np.arange(128) / TFFT            # Hz
power = rng.exponential(size=(len(freqs), len(times)))

# Add an artificial frequency track to the noisy power map.
f0, fdot = 115.0, -0.0078125                  # Hz, Hz/s
track = f0 + fdot * times
bins = np.rint((track - freqs[0]) * TFFT).astype(int)
power[bins, np.arange(len(times))] += 10

# Select local maxima above the equalized-power threshold.
pt, pf, _, _ = pm.make_peakmap_from_spectrogram(
    times, freqs, power, threshold=2.5
)

# Search over trial frequency derivatives.
rates = np.linspace(-0.015625, 0, 129)        # Hz/s
counts = hm.hfdf_hough_fast(pt, pf, TFFT, rates, t0=0.0)

# Find the parameters with the largest number of votes.
f_grid = pf.min() + np.arange(counts.shape[1]) / TFFT
row, col = np.unravel_index(counts.argmax(), counts.shape)

print(f"Recovered frequency: {f_grid[col]:.2f} Hz")
print(f"Recovered spin-down: {rates[row]:.6f} Hz/s")
print(f"Votes: {counts[row, col]:.0f}")
```

The fast FH uses a Numba-compiled counting loop for float64 peakmaps;
`hm.hfdf_hough_numpy` and the original `hm.hfdf_hough` remain available
as reference implementations.

The largest number of votes should be close to the input frequency of 115 Hz and spin-down of $-0.0078125$ Hz/s. Finite grid spacing and noise limit the recovery precision. This is a demonstration of peak voting, not a physical strain-injection or sensitivity study. For realistic injections, use the signal providers, response and SFT processing tools in the GFH and FH tutorials.

## What is implemented?

PyHough is organized into small modules that can be used individually or together in a search.

| Module | Main features |
| --- | --- |
| [`FFTing`](src/pyhough/FFTing.py) | Fourier-domain data processing: recover strain from Fourier transforms, shorten FFTs, apply windows, estimate noise using running-median or autoregressive methods, estimate long-reference PSDs for short FFTs, generate Gaussian noise and heterodyne data (remove a known phase evolution). |
| [`pm`](src/pyhough/pm.py) | Make time-frequency peakmaps, select local maxima, correct frequencies for detector motion, and estimate the empirical probability of selecting noise peaks. |
| [`hm`](src/pyhough/hm.py) | Standard Frequency-Hough maps, spin-down grids and plotting. |
| [`gfh`](src/pyhough/gfh.py) | Generalized Frequency-Hough maps, uniform/nonuniform grids, expected noise counts and standard deviations using per-SFT peak probabilities, and physical-parameter plotting. |
| [`signal_simulations`](src/pyhough/signal_simulations.py), [`provider_injections`](src/pyhough/provider_injections.py) | Simulate monochromatic signals, linear frequency drifts, Doppler-modulated CWs, power-law frequency tracks and compact-binary inspirals with post-Newtonian frequency evolution. |
| [`inject`](src/pyhough/inject.py) | Source and detector geometry, antenna response, phase integration and adding simulated signals to Fourier-domain strain data. |
| [`cand_sel`](src/pyhough/cand_sel.py) | Compute critical ratios, select candidates from Hough maps using several ranking strategies, and compare recovered parameters with injections. |
| [`physics`](src/pyhough/physics.py), [`time_conversions`](src/pyhough/time_conversions.py), [`obs_runs`](src/pyhough/obs_runs.py) | Inspiral physics, parameter and time conversions, and observing-run information. |

A common ranking statistic is the **critical ratio** (CR):

$$
\mathrm{CR}=\frac{N-\mu}{\sigma},
$$

where $N$ is the measured number of votes, and $\mu$ and $\sigma$ describe the expected background. A large CR is a reason to investigate a candidate; it is not by itself evidence of a detection or a calibrated search-wide false-alarm probability.

### Numba acceleration and reproducible benchmarks

Both the standard FH (`hfdf_hough_fast`) and nonuniform-grid GFH
(`LongT_GENERALIZED_fasthough_nonuni`) use CPU-only
[Numba](https://numba.pydata.org/) compiled counting kernels. The
original and vectorized NumPy implementations remain available for
numerical validation and timing comparisons.

The tables below are example measurements from the reproducible
[benchmark script](docs/benchmarks/benchmark_hough_speedups.py).
Each row compares implementations on the same synthetic peakmap.
Times are the median of three warm calls on an AMD EPYC 9V74, with
Python 3.12.16, NumPy 2.5.5 and Numba 0.68.1. Initial compilation is
excluded.

**FH** — comparison with both the original `hfdf_hough` and the
vectorized, optimized `hfdf_hough_numpy` implementation (1,800 s FFTs,
about 1,000 frequency bins and 50% time overlap):

| FFTs | Peaks | Slopes | Original (ms) | NumPy (ms) | Numba (ms) | vs original | vs NumPy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 15,000 | 51 | 253.00 | 9.94 | 2.80 | **90x** | **3.5x** |
| 1,000 | 50,000 | 101 | 1,435.01 | 42.55 | 37.62 | **38x** | **1.1x** |
| 2,000 | 200,000 | 101 | 3,290.03 | 283.84 | 81.98 | **40x** | **3.5x** |

**GFH** — comparison with the original `hfdf_hough_transients` and the
optimized nonuniform GFH before Numba (4 s FFTs with 50% overlap,
150–190 Hz, braking index 11/3, 100 trial slopes):

| FFTs | Peaks | Legacy / nonuniform bins | Original (ms) | NumPy (ms) | Numba (ms) | vs original | vs NumPy |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 2,000 | 251 / 160 | 173.15 | 9.80 | 1.29 | **135x** | **7.6x** |
| 500 | 10,000 | 251 / 160 | 830.08 | 57.50 | 4.02 | **207x** | **14.3x** |
| 1,000 | 50,000 | 251 / 160 | 1,604.80 | 229.93 | 21.81 | **74x** | **10.5x** |

The original GFH uses a uniform transformed-frequency grid and one vote
per FFT per pixel, whereas the optimized GFH uses a nonuniform grid and
peak accumulation. Consequently, the comparison with the original GFH
includes the change in algorithm and grid geometry; it is not a
pure Numba speedup or a comparison of identical output maps.

The benchmark verifies exact equality across all three FH implementations
and between the two nonuniform GFH implementations. These speedups apply
to map construction, not an entire search, and vary with hardware, peak
density, grid geometry and system load.

Reproduce **all table entries**, including both original-code baselines,
from the root of a PyHough checkout:

```bash
python -m pip install -e .
PYTHONPATH=src python docs/benchmarks/benchmark_hough_speedups.py
```

The script prints Markdown tables with the measured times and both speedup
ratios; change the number of warm repetitions using `--repeats 5`.
The numerical-equivalence and timing tests are also available via
`python -m pytest -q -s tests/test_fh_timing.py tests/test_gfh_timing.py`.

### Simulate and recover signals

The package includes injection and recovery drivers for standard CWs and transient CWs. They provide examples of how to combine data processing, signal simulation, peakmap generation, the Hough transform and candidate selection. View their command-line options with:

```bash
python -m pyhough.run_cw_injection --help
python -m pyhough.run_tcw_injection --help
```

The drivers can work with SFDB data and science-segment files. Specify the paths appropriate to your own data; the default paths are examples. Newtonian power-law tracks can be recovered with GFH, and higher-order post-Newtonian inspirals can be injected to test how well an approximate search template recovers them.

### Working with real detector data

- [GWOSC](https://gwosc.org/) provides public gravitational-wave strain data and tutorials.
- [`gwosc-cw`](https://github.com/andrew-l-miller/gwosc) handles the creation and reading of Fourier-data files (SFDBs) and science-segment information. Import it as `gwosc_cw`; it is not the official `gwosc` Python API.
- [`BinaryGFH`](https://github.com/andrew-l-miller/BinaryGFH) is the companion production workflow for long-duration compact-binary searches. It builds on PyHough for coarse searches, coincidence between detectors, follow-up, injections and population-level sensitivity calculations.

PyHough is the reusable signal-processing and Hough-analysis layer; the companion packages handle much of the large-scale data management and search orchestration.

## Development and scientific validation

To work on the source code, rather than just install the published release:

```bash
git clone https://github.com/andrew-l-miller/pyhough.git
cd pyhough
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
```

For development against local checkouts of both PyHough and its data package:

```bash
python -m pip install -e /path/to/gwosc -e /path/to/pyhough
```

PyHough requires GWOSC-CW 0.0.2 or later. For scientific production runs, record the exact tested versions of PyHough, GWOSC-CW and any workflow package, together with the PSD method, FFT duration, thresholds and search configuration.

The tests cover Fourier transforms and PSD estimation, peak selection, FH/GFH voting, known numerical results, signal injection and recovery, candidate statistics, and independent statistical calibration of number counts and critical ratios in simulated noise. Some integration tests may require optional dependencies or data fixtures. Simulated-noise tests are valuable for finding implementation errors, but they do not replace validation on real detector data or an observing-run-specific sensitivity and false-alarm analysis.

Contributions are welcome, especially new tutorials, improved documentation, new signal models, performance optimizations with numerical validation, and tests covering additional search configurations. Please open an issue or submit a pull request.

## References and citation

If you use PyHough in your research, please cite the [version-independent Zenodo software record](https://doi.org/10.5281/zenodo.15512454) and the relevant method papers:

### Frequency-Hough: all-sky searches for continuous waves from rotating neutron stars

```bibtex
@article{Astone:2014esa,
    author = "Astone, Pia and Colla, Alberto and D'Antonio, Sabrina and Frasca, Sergio and Palomba, Cristiano",
    title = "{Method for all-sky searches of continuous gravitational wave signals using the frequency-Hough transform}",
    eprint = "1407.8333",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    doi = "10.1103/PhysRevD.90.042002",
    journal = "Phys. Rev. D",
    volume = "90",
    number = "4",
    pages = "042002",
    year = "2014"
}
```

### Generalized Frequency-Hough: long-duration signals from isolated neutron stars

```bibtex
@article{Miller:2018rbg,
    author = "Miller, Andrew and others",
    title = "{Method to search for long duration gravitational wave transients from isolated neutron stars using the generalized frequency-Hough transform}",
    eprint = "1810.09784",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    doi = "10.1103/PhysRevD.98.102004",
    journal = "Phys. Rev. D",
    volume = "98",
    number = "10",
    pages = "102004",
    year = "2018"
}
```

### Generalized Frequency-Hough: low-mass primordial black hole and ultracompact binaries

```bibtex
@article{Miller:2020kmv,
    author = "Miller, Andrew L. and Clesse, S\'ebastien and De Lillo, Federico and Bruno, Giacomo and Depasse, Antoine and Tanasijczuk, Andres",
    title = "{Probing planetary-mass primordial black holes with continuous gravitational waves}",
    eprint = "2012.12983",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.HE",
    doi = "10.1016/j.dark.2021.100836",
    journal = "Phys. Dark Univ.",
    volume = "32",
    pages = "100836",
    year = "2021"
}

@article{Miller:2024jpo,
    author = "Miller, Andrew L. and Aggarwal, Nancy and Clesse, Sebastien and De Lillo, Federico and Sachdev, Surabhi and Astone, Pia and Palomba, Cristiano and Piccinni, Ornella J. and Pierini, Lorenzo",
    title = "{Method to search for inspiraling planetary-mass ultracompact binaries using the generalized frequency-Hough transform in LIGO O3a data}",
    eprint = "2407.17052",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    doi = "10.1103/PhysRevD.110.082004",
    journal = "Phys. Rev. D",
    volume = "110",
    number = "8",
    pages = "082004",
    year = "2024"
}
```


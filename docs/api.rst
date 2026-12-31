API
===

Peakmaps and Doppler corrections
--------------------------------

Start with a spectrogram whose rows are frequencies and whose columns are time
bins. Use :func:`~pyhough.pm.make_peakmap_from_spectrogram` to select peaks
above a threshold. It returns peak times, frequencies, powers and cumulative
peak counts.

.. automodule:: pyhough.pm

Frequency-Hough transform
-------------------------

Pass peak times in seconds, grouped by time, and frequencies in Hz to
:func:`~pyhough.hm.hfdf_hough_fast`. Each map row corresponds to a spin-down in Hz/s.
The fast implementation uses a Numba-compiled counting loop for float64 inputs.
The original :func:`~pyhough.hm.hfdf_hough` and vectorized
:func:`~pyhough.hm.hfdf_hough_numpy` remain available as reference implementations.
Other input dtypes use the NumPy implementation.
Columns give the frequency at ``t0`` in bins of width ``1 / Tsft`` Hz.

.. automodule:: pyhough.hm

Generalized frequency-Hough transform
-------------------------------------

Use :func:`~pyhough.gfh.make_hm_job_struct` to configure the search. For
:func:`~pyhough.gfh.hfdf_hough_transients`, the first two rows of ``peaks``
contain times in days and frequencies in Hz. The function returns the count
map and updated search settings.

For an optional full-power search, pass the entire PSD-normalized
spectrogram to :func:`~pyhough.gfh.full_power_gfh`. No peak threshold or local
maximum selection is performed. The output contains the power sum, the number
of contributing spectrogram pixels, and the ideal-noise critical ratio.

.. code-block:: python

    from pyhough import gfh

    P, N, CR, info = gfh.full_power_gfh(
        alltimes, freqs, normalized_power, hm_job.copy()
    )
    gfh.plot_hm(CR, info, lab="Power critical ratio")

    # Optional: exact per-template significance under independent noise
    p_value, Z = gfh.full_power_significance(P, N)

The spectrogram must have shape (number of frequencies, number of SFTs);
times are in MJD and frequencies are in Hz. NaN pixels are excluded; zeros
are valid powers, so omit missing SFTs or mark them with NaN.
For independent exponential powers of mean one, 2P follows a chi-squared
distribution with 2N degrees of freedom, and CR = (P - N) / sqrt(N).
The standardized CR approaches a Gaussian at large N; it is not exactly
Gaussian for finite N. The optional significance conversion uses the exact
Gamma survival function and inverse standard-normal CDF, so Z is standard
normal under the independent continuous noise model at any N > 0.
These are per-template probabilities, not map-wide false-alarm probabilities.
Overlapping SFTs and estimated PSDs may require empirical calibration.
Do not use the peak-count critical-ratio routines for a power-sum map.

.. automodule:: pyhough.gfh

Candidate selection
-------------------

Rank candidates in a Hough map and compare their parameters with an injected
signal.

.. automodule:: pyhough.cand_sel

Fourier transforms
------------------

Work with short Fourier transforms (SFTs), change the sampling rate and generate
noise.

.. automodule:: pyhough.FFTing

Signal simulations
------------------

Generate sinusoidal, continuous-wave and binary inspiral signals.

.. automodule:: pyhough.signal_simulations

Signal injection and detector response
--------------------------------------

Define the source and detector, compute the antenna response and add a signal to
an SFT.

.. automodule:: pyhough.inject

Injection providers
-------------------

Build a callable that supplies a simulated signal for each time segment.

.. automodule:: pyhough.provider_injections
   :special-members: __call__

.. py:data:: PROVIDER_REGISTRY

   Maps signal names to provider functions.

Binary inspiral physics
-----------------------

Convert between chirp mass, frequency and the parameters of the generalized
transform.

.. automodule:: pyhough.physics

Observing runs
--------------

Look up observing periods and check the times of science segments.

.. automodule:: pyhough.obs_runs

.. py:data:: OBS_RUNS

   Maps run names to observing periods.

Time conversions
----------------

Convert between GPS seconds, UTC and Modified Julian Date.

.. automodule:: pyhough.time_conversions

.. py:data:: GPS_EPOCH

   GPS time starts at midnight UTC on 6 January 1980.

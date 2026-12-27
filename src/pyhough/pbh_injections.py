"""Explicit compatibility mode for MATLAB's PBH band injection.

The legacy SFDB stores strain scaled by 1e20; its short FFT convention is
Python's internal sqrt(2)*FFT divided by sqrt(2). This module deliberately
does not change the existing injection providers' amplitude conventions.
"""
import numpy as np
from pyhough import FFTing, inject, provider_injections, time_conversions
from pyhough.pbh_pn import pn_frequency_amplitude


class MatlabPBHInjection:
    """Reproduce the method-A downsampled PBH injection.

    The source is the saved MATLAB struct with physical h0. The signal uses
    the search start for its phase clock, as in inject_power_law_signal.m.
    Explicit PN sources use their own epoch and optional band-exit gate.
    Doppler phase is excluded (the MATLAB PBH branch sets ph2=0). It is not a general replacement for other providers.
    """
    def __init__(self, source, gps_start, freqs, band, dt, detector, *, strain_scale=1e20):
        self.source = source
        self.gps_start = float(gps_start)
        self.start_mjd = float(time_conversions.gps2mjd(gps_start))
        self.freqs = np.asarray(freqs, dtype=float)
        self.band = np.asarray(band, dtype=float)
        self.strain_scale = float(strain_scale)
        if not np.isclose(source["n"], 11/3):
            raise ValueError("Only PBH inspiral injection is supported")
        self.pn = bool(source.get("PN_order", 0) or "signal_duration" in source)
        if self.pn:
            if not all(k in source for k in ("tau_PN", "m1", "m2", "PN_order")):
                raise ValueError("Initialize PN source before injection")
            self.start_mjd = float(source["t00"])
        if abs(float(source["t00"])-self.start_mjd)*86400 > 2e-6:
            raise ValueError("Source epoch must equal the search epoch")
        if detector not in ("H", "L", "H1", "L1"):
            raise ValueError("Need H1 or L1")
        if self.freqs.size < 2 or not np.all(np.diff(self.freqs) > 0):
            raise ValueError("Need a nonempty increasing cropped band")
        self.dsfact, self.norm = FFTing.calc_dsfact(dt, *self.band)
        if self.dsfact <= 1:
            raise ValueError("This compatibility path is only for downsampled injections")
        self.sample_dt = dt*self.dsfact
        self.fr1 = self.freqs[0]
        self.provider = provider_injections.provider_power_law(
            source["f0"], source["n"], source["h0"], k=abs(source["kn"]))
        self.sky = inject.Source(source["a"], source["d"], source["psi"], source["cosiota"])
        antenna = inject.ligoh() if detector in ("H", "H1") else inject.ligol()
        self.nsid = 10000
        self.sid1 = np.real(inject.sidereal_lf_series(
            source["a"], source["d"], 0., 0., antenna, self.nsid))
        self.sid2 = np.real(inject.sidereal_lf_series(
            source["a"], source["d"], 0., 45., antenna, self.nsid))

    def samples(self, gps):
        """Independent waveform, in MATLAB's scaled strain and FFT units."""
        mjd = float(time_conversions.gps2mjd(gps))
        tt = ((mjd-self.start_mjd)*86400
              + self.sample_dt*np.arange(len(self.freqs))
              + time_conversions.tdt2tdb(mjd))
        if self.pn:
            amps, freq = pn_frequency_amplitude(tt, self.source)
            if "signal_duration" in self.source:
                amps = np.where((freq >= self.band[0]) & (freq <= self.band[1]), amps, 0.)
            elif np.max(freq) >= self.band[1]:
                raise ValueError("Initialize PN source with a band-exit gate")
        else:
            amps, freq = self.provider(tt, 0, None)
            if not np.all(np.isfinite(freq)) or np.max(freq) >= self.band[1]:
                raise ValueError("Reference track reaches band exit; initialize a gated 0PN source")
        amps = amps*self.strain_scale
        st = (time_conversions.gmst(mjd) + self.sample_dt*np.arange(len(tt))
              * (86400.0/86164.09053083288)/3600)
        i1 = np.mod(np.floor(st*(self.nsid-1)/24+0.5).astype(int), self.nsid-1)
        shifted = freq-self.fr1
        # Preserve the historical MATLAB per-SFT phase expression exactly.
        phase = 2*np.pi*np.mod(np.cumsum(shifted)*np.r_[0., np.diff(tt)], 1.)
        hp, hc = self.sky.Hp(), self.sky.Hc()
        signal_t = amps*(hp*self.sid1[i1]+hc*self.sid2[i1])*np.exp(1j*phase)
        signal_f = np.fft.fft(signal_t)*self.norm
        return dict(tt=tt, simamps=amps, fsss=freq, inject_fs=shifted,
                    Hp=hp, Hc=hc, sid1=self.sid1, sid2=self.sid2, i1=i1+1,
                    signal_t_ref=signal_t, sim=signal_f,
                    dtori=self.sample_dt, NORM=self.norm)

    def add_to_sft(self, spectrum, gps, *, samples=None):
        """Add MATLAB-convention signal to the Python sqrt(2)*FFT spectrum."""
        spectrum = np.asarray(spectrum)
        if spectrum.shape != self.freqs.shape:
            raise ValueError("Cropped FFT and signal band must have equal shapes")
        if not np.any(spectrum):
            return spectrum.copy()
        samples = self.samples(gps) if samples is None else samples
        # A MATLAB FFT and its injected increment both transform by sqrt(2).
        return spectrum + np.sqrt(2)*samples["sim"]

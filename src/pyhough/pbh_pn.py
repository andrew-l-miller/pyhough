"""Nonspinning, strictly truncated TaylorT3 injections for the PBH campaign.

Keep the leading-order quadrupole amplitude and Newtonian recovery templates.
The source structure has the same fields and MJD units as MATLAB.
"""
import numpy as np
from scipy.optimize import brentq
from . import physics, signal_simulations

ORDERS = (0, 1, 1.5, 2, 2.5, 3, 3.5)


def pn_frequency(source, tau):
    return signal_simulations.cbc_calc_pn_freq(
        source["m1"], source["m2"], tau, source["PN_order"])[0]


def validate_pn_options(order, q):
    order, q = float(order), float(q)
    if order not in ORDERS or not np.isfinite(q) or not 0 < q <= 1:
        raise ValueError("Invalid PN order or mass ratio q (0 < q <= 1)")
    return order, q


def initialize_pn_source(source, order, q, maxf=None):
    """Copy the source and solve for TaylorT3 time-to-merger at f0 and maxf."""
    order, q = validate_pn_options(order, q)
    s = dict(source)
    for key in ("tau_band_end", "signal_duration", "signal_fmax"):
        s.pop(key, None)
    mc, f0 = float(s["mc"]), float(s["f0"])
    if not np.all(np.isfinite([mc, f0])) or min(mc, f0) <= 0:
        raise ValueError("Positive finite chirp mass and f0 required")
    m1 = mc * (1+q)**(1/5) / q**(3/5)
    s.update(PN_order=order, q=q, m1=m1, m2=q*m1)

    def tau_at(f):
        tau0 = float(physics.calc_time_to_coalescence(mc, f))
        if order == 0:
            return tau0
        def residual(t):
            return float(pn_frequency(s, t)) - f
        lo, hi = .8*tau0, 1.2*tau0
        if not residual(lo) > 0 > residual(hi):
            raise ValueError("TaylorT3 root not bracketed on inspiral branch")
        return brentq(residual, lo, hi, xtol=1e-12, rtol=1e-14)

    s["tau_PN"] = tau_at(f0)
    if maxf is not None:
        maxf = float(maxf)
        if not np.isfinite(maxf) or maxf <= f0:
            raise ValueError("Upper frequency must exceed injected f0")
        end = tau_at(maxf)
        duration = s["tau_PN"] - end
        if duration <= 0:
            raise ValueError("TaylorT3 frequency must increase across band")
        s.update(tau_band_end=end, signal_duration=duration, signal_fmax=maxf)
    return s


def pn_frequency_amplitude(times, source):
    """Return physical strain and frequency; hold frequency, zero strain outside support."""
    t = np.asarray(times, dtype=float)
    if "signal_duration" in source:
        end = source["signal_duration"]
        active = (t >= 0) & (t <= end)
        t = np.clip(t, 0, end)
    else:
        active = np.ones(t.shape, bool)
    f = pn_frequency(source, source["tau_PN"]-t)
    if np.any(~np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("Invalid TaylorT3 frequency")
    amp = source["h0"] * (f/source["f0"])**(2/3)
    return np.where(active, amp, 0.), f


def fit_pn_to_0pn(source, times, tref):
    """Weighted GFH linear fit for candidate matching, not a new injection."""
    t = np.asarray(times, float).ravel()
    f = pn_frequency(source, source["tau_PN"]-t)
    T = np.ptp(t)
    if T <= 0 or not np.all(np.isfinite(f) & (f > 0)):
        raise ValueError("Invalid PN fitting interval")
    w = (f/np.max(f))**(11/3)  # sqrt of MATLAB weight f^(22/3)
    A = np.column_stack((np.ones(t.size), (t-tref)/T))
    x, slope = np.linalg.lstsq(A*w[:, None], f**(-8/3)*w, rcond=None)[0]
    kn = 3/8*slope/T
    if x <= 0 or kn >= 0:
        raise ValueError("Invalid Newtonian fit")
    f0 = x**(-3/8)
    df0 = abs(kn)*f0**(11/3)
    epoch = source["t00"] + tref/86400
    s = dict(source, x0=x, f0=f0, kn=kn, mc=float(physics.calc_mc_with_k(abs(kn))),
             df0=df0, PN_order=0, tau=f0/((source["n"]-1)*df0),
             t00=epoch, pepoch=epoch, fepoch=epoch)
    for k in ("tau_PN", "tau_band_end", "signal_duration", "signal_fmax", "m1", "m2", "q"):
        s.pop(k, None)
    return s


def recovery_reference(source, epoch, duration):
    """MATLAB pbh_shift_sour PN branch, fit only the active interval."""
    if source.get("PN_order", 0) <= 0:
        raise ValueError("Positive PN order required for fitted recovery reference")
    T = min(duration, source.get("signal_duration", duration))
    return fit_pn_to_0pn(source, np.linspace(0, T, 1000),
                        (epoch-source["t00"])*86400)

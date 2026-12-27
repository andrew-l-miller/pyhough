"""Coalescence guards shared by all PBH heterodyne follow-up paths."""
import numpy as np
from . import time_conversions


class HeterodyneWindowError(ValueError):
    """No usable in-band heterodyne window."""


class HeterodyneCoalescenceError(HeterodyneWindowError):
    """The requested Newtonian template is singular within its time window."""


def frequency_track(t, f0, k, n):
    """Real inspiral frequency; reject rather than extrapolate or clip."""
    q = 1 - abs(k)*(n-1)*f0**(n-1)*np.asarray(t, dtype=float)
    # A few ulps around zero are indistinguishable from the singularity.
    if np.any(~np.isfinite(q) | (q <= 8*np.finfo(float).eps)):
        raise HeterodyneCoalescenceError("Heterodyne track reaches coalescence")
    return f0*q**(-1/(n-1))


def validate_heterodyne_window(source, duration):
    """Require a real template over the full requested interval.

    Use the actual GPS analysis start, MJD reference epoch and TDB correction.
    Actual samples are checked again during heterodyning (including padding).
    """
    frequency_track(phase_time(source,source["tstart"]+duration),
                    source["f0"],source["kn"],source["n"])

def phase_time(source, gps):
    """Seconds from the template epoch, in the heterodyne phase clock."""
    mjd = time_conversions.gps2mjd(gps)
    return (mjd-source["pepoch"])*86400+time_conversions.tdt2tdb(mjd)


def band_limited_duration(source, duration, tfft, *, start=None, maxf=None):
    """Largest safe trailing window, rounded down to a half-SFT hop if clipped.

    The original start and phase epoch never move. Test the actual GPS/TDB
    endpoint against the analytical band-exit time, without evaluating a
    divergent frequency. Unclipped windows retain their requested duration.
    """
    start = source["tstart"] if start is None else start
    maxf = source["maxf"] if maxf is None else maxf
    f0,n,k = source["f0"],source["n"],abs(source["kn"])
    if not (np.all(np.isfinite([f0,n,k,maxf,duration,tfft])) and
            f0>0 and maxf>0 and n>1 and tfft>0 and duration>=tfft):
        raise HeterodyneWindowError("Invalid or shorter than one follow-up SFT")
    rate = k*(n-1)*f0**(n-1)
    if rate == 0:
        if f0>maxf:
            raise HeterodyneWindowError("Constant template above search band")
        return float(duration)
    # q_band is strictly positive; protect against the numerical singularity too.
    q_band = max((f0/maxf)**(n-1),8*np.finfo(float).eps)
    t_band = (1-q_band)/rate
    def safe(d):
        return phase_time(source,start+d)<=t_band
    if safe(duration):
        return float(duration)
    if not safe(tfft):
        raise HeterodyneWindowError("No complete SFT before upper band exit")
    # Binary search whole hop counts. No arbitrary 95% margin, and no
    # GPS/MJD inverse approximation that can round past the band edge.
    hop = tfft/2
    lo,hi = 2,int(np.floor(duration/hop))
    while lo<hi:
        mid = (lo+hi+1)//2
        if safe(mid*hop):
            lo=mid
        else:
            hi=mid-1
    return lo*hop


def complete_sft_mask(gps, start, duration, tfft):
    """All samples of each overlapping SFT must fit inside the window."""
    dt = np.asarray(gps,dtype=float)-start
    return (dt>=0)&(dt+tfft<=duration)

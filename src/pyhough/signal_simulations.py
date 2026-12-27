import numpy as np
from pyhough import physics,pm

def simulate_sinusoid(tt,f0,h0):
    freqs = f0 * np.ones((len(tt)))
    amps = h0 * np.ones((len(tt)))
    return amps,freqs


def simulate_sinusoid_with_drift(tt,f0,fdot,h0):
    freqs = f0 + fdot * tt
    amps = h0 * (freqs / f0)**2
    return amps,freqs

def simulate_cw(tt,f0,fdot,alpha,delta,h0,vs):
    
    _, freqs_no_dopp = simulate_sinusoid_with_drift(tt, f0, fdot, h0=0.0)  # dummy h0
    vec_n = pm.astro2rect([alpha,delta],1)
    freqs = freqs_no_dopp * (1 + np.dot(vec_n,vs.T))
    amps = h0 * (freqs_no_dopp / f0)**2
    return amps,freqs

def simulate_power_law(tt,f0,k,n,h0):
    const=k * (n-1) * f0**(n-1)
    
    if n == 1:
        fsss = f0 * np.exp(-k * tt)
    elif n == 11/3:
        fsss = f0 * (1 - const * tt)**(-1. / (n-1))
    else:
        fsss = f0 * (1 + const * tt)**(-1. / (n-1))
    
    if (n < 6.8) & (n != 11/3):
        amps = h0 * fsss**2 / f0**2 # ns
    elif (n >= 6.8) & (n < 7.2):
        amps = h0 * fsss**3 / f0**3 #rmode
    elif n == 11/3:
        amps = h0 * fsss**(2/3) / f0**(2/3) #binary

 
    return amps,fsss


def simulate_cbc_pn(tt, m1, m2, t_c, h0, order=3.5):
    """
    tt: absolute time array in GPS seconds (or any consistent absolute time base)
    t_c: coalescence time in same units as tt
    """
    tau = t_c - tt  # seconds-to-merger

    freqs, _, _ = cbc_calc_pn_freq(m1, m2, tau, order=order)

    amps = np.full_like(freqs, h0, dtype=float)  # placeholder amplitude
    return amps, freqs


def cbc_calc_pn_freq(m1, m2, tau, order=3.5):
    """Strictly truncated nonspinning TaylorT3 GW frequency (MATLAB convention).

    Component masses are in solar masses, tau in seconds to formal
    coalescence. Return (frequency, Newtonian frequency, absolute difference)
    in Hz. Re-expand x**(3/2) and retain only terms through the specified
    order: 0, 1, 1.5, 2, 2.5, 3 or 3.5.
    """
    order = float(order)
    if order not in (0, 1, 1.5, 2, 2.5, 3, 3.5):
        raise ValueError("order must be one of {0, 1, 1.5, 2, 2.5, 3, 3.5}")
    m1,m2,tau = (np.asarray(v,float) for v in (m1,m2,tau))
    if np.any(~np.isfinite(tau)) or np.any(tau <= 0):
        raise ValueError("tau (seconds to merger) must be finite and strictly positive")
    if any(np.any(~np.isfinite(m) | (m <= 0)) for m in (m1,m2)):
        raise ValueError("Component masses must be finite and strictly positive")

    const = physics.constants()
    c,G,Msun = const["c"],const["G"],const["Msun"]
    M = (m1+m2)*Msun
    nu = m1*m2/(m1+m2)**2
    theta = nu*c**3/(5*G*M)*tau
    u = theta**(-1/8)
    f0 = c**3/(8*np.pi*G*M)*u**3

    # Coefficients of the PN expansion of x(theta).
    a2 = 743/4032 + 11*nu/48
    a3 = -np.pi/5
    a4 = 19583/254016 + 24401*nu/193536 + 31*nu**2/288
    a5 = np.pi*(-11891/53760 + 109*nu/1920)
    a6 = (-10052469856691/6008596070400 + np.pi**2/6
          + 107*0.577215664901533/420 - 107*np.log(theta/256)/3360
          + (3147553127/780337152 - 451*np.pi**2/3072)*nu
          - 15211*nu**2/442368 + 25565*nu**3/331776)
    a7 = np.pi*(-113868647/433520640 - 31821*nu/143360 + 294941*nu**2/3870720)

    # Re-expansion of x**(3/2), not the untruncated power of a PN polynomial.
    coefficients = (1.5*a2, 1.5*a3, 1.5*a4+3/8*a2**2,
                    1.5*a5+3/4*a2*a3,
                    1.5*a6+3/4*a2*a4+3/8*a3**2-a2**3/16,
                    1.5*a7+3/4*a2*a5+3/4*a3*a4-3/16*a2**2*a3)
    correction = np.zeros_like(f0)
    for power, coefficient in enumerate(coefficients,2):
        if order >= power/2:
            correction += coefficient*u**power
    f = f0 + f0*correction
    return f, f0, np.abs(f-f0)

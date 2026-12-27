"""Strict TaylorT3 matching and bounded-inspiral physics (no SFDB required)."""
import numpy as np
from scipy.optimize import brentq
from pyhough import physics, signal_simulations as sim
from pyhough.pbh_pn import (initialize_pn_source, pn_frequency,
                           pn_frequency_amplitude, recovery_reference)

CONFIGS = [(9226,4,.01211064), (5190,3,.01710384), (2307,2,.02782295),
           (577,1,.06392035), (314,.5,.09221993)]


def test_strict_truncation_1pn():
    m1,m2,tau=.1,.03,np.array([100.,1000.])
    nu=m1*m2/(m1+m2)**2
    c=physics.constants()
    theta=nu*c["c"]**3*tau/(5*c["G"]*(m1+m2)*c["Msun"])
    f,fN,_=sim.cbc_calc_pn_freq(m1,m2,tau,1)
    np.testing.assert_allclose(f/fN,1+1.5*(743/4032+11*nu/48)*theta**(-.25),
                               rtol=1e-14)
    untruncated=fN*(1+(743/4032+11*nu/48)*theta**(-.25))**1.5
    assert np.all(untruncated>f)  # higher-order terms must be absent


def test_pn_campaign_parameter_sweep():
    max_residual=0.
    for duration,tfft,mc in CONFIGS:
        qa=brentq(lambda q: 2.5*q**.6/(1+q)**.2-mc,1e-12,1)
        for q in (1.,qa):
            for f0 in (71.,77.,84.5):
                k=physics.calc_k(mc)
                base=dict(mc=mc,n=11/3,f0=f0,h0=2e-23,kn=k,t00=60000.)
                newt=initialize_pn_source(base,0,q,169)
                pn=initialize_pn_source(base,3.5,q,169)
                np.testing.assert_allclose((pn["m1"]*pn["m2"])**.6/
                                           (pn["m1"]+pn["m2"])**.2,mc,rtol=1e-12)
                t=np.linspace(0,min(duration,newt["signal_duration"]),1000)
                amp,f=pn_frequency_amplitude(t,newt)
                expected=(f0**(-8/3)-8/3*k*t)**(-3/8)
                np.testing.assert_allclose(f,expected,rtol=1e-12)
                np.testing.assert_allclose(amp,base["h0"]*(f/f0)**(2/3),rtol=1e-12)
                a,f=pn_frequency_amplitude([0,pn["signal_duration"]],pn)
                np.testing.assert_allclose(f,[f0,169],atol=1e-9,rtol=0)
                np.testing.assert_allclose(a,base["h0"]*(f/f0)**(2/3))
                a,f=pn_frequency_amplitude([-1,pn["signal_duration"]+1,pn["tau_PN"]+1],pn)
                np.testing.assert_array_equal(a,0.)
                assert np.all(np.isfinite(f))
                epoch=base["t00"]+duration/2/86400
                fit=recovery_reference(pn,epoch,duration)
                assert fit["kn"]<0 and fit["PN_order"]==0 and "signal_duration" not in fit
                t=np.linspace(0,min(duration,pn["signal_duration"]),1000)
                f=pn_frequency(pn,pn["tau_PN"]-t)
                ffit=(fit["x0"]+(8/3)*fit["kn"]*(t-(epoch-base["t00"])*86400))**(-3/8)
                residual=np.max(abs(ffit-f))*tfft
                max_residual=max(residual,max_residual)
                assert residual<1
    print(f"30 tracks; worst weighted Newtonian-fit residual: {max_residual:.6f} bins")


if __name__=="__main__":
    test_strict_truncation_1pn()
    test_pn_campaign_parameter_sweep()

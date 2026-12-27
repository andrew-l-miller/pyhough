"""Newtonian PBH heterodyne + residual FH follow-up.

Compatibility with pbh_search_follow_up_v2 and pbh_fu_het_cands_sfdbs_v2.
Inputs use MATLAB MJD epochs, GPS master starts, Hz, seconds, and 11-row
residual candidates (not the 17-row GFH candidates). The legacy decision
rules are retained explicitly; see the science_weights option.
"""
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.special import erfcinv

from pyhough import FFTing, pm, time_conversions
from pyhough.pbh_injections import MatlabPBHInjection
from pyhough.pbh_heterodyne import (HeterodyneCoalescenceError, HeterodyneWindowError,
                                   frequency_track, validate_heterodyne_window,
                                   band_limited_duration, complete_sft_mask, phase_time)


def source_from_candidate(cand, start_gps, band, detector):
    c = np.asarray(cand, float).reshape(17)
    if not np.isclose(c[6], 11/3):
        raise ValueError("Newtonian PBH candidates only")
    return dict(ecl=c[1:3], f0=c[13], n=c[6], df0=abs(c[14]),
                x0=c[0], kn=abs(c[3]), dur=c[9], fepoch=c[8],
                pepoch=c[8], ux=c[12], uk=c[7], tfft=1/c[10],
                det=detector, nc=c[4], cr=c[5], tstart=start_gps,
                minf=band[0], maxf=band[1])


def uncertainty_trials(source, enabled=True):
    """Same k-major, x-minor ordering as MATLAB get_all_combos for PBHs."""
    s = dict(source, kn=abs(source["kn"]))
    if not enabled:
        return [s]
    trials = []
    for k, x in sorted(set(product(
            [s["kn"]-s["uk"], s["kn"], s["kn"]+s["uk"]],
            [s["x0"]-s["ux"], s["x0"], s["x0"]+s["ux"]]))):
        if x <= 0:
            raise ValueError("Unphysical uncertainty trial")
        f = x**(-1/(s["n"]-1))
        trials.append(dict(s, kn=abs(k), x0=x, f0=f, df0=abs(k)*f**s["n"]))
    return trials



def injection_uncertainty_trials(ls, hs, enabled=True, *, cr_threshold=5.):
    """Production injection-efficiency grid: half-bin offsets, nearest first.

    If only one detector exceeds the coarse CR threshold, both use its
    template coordinates, while retaining their own detector metadata.
    """
    if not enabled:
        return [dict(ls)], [dict(hs)]
    def coords(s):
        u = np.linspace(-.5,.5,3)
        a = np.unique(np.array(list(product(s["kn"]+u*s["uk"],
                                            s["x0"]+u*s["ux"]))),axis=0)
        d = ((a[:,0]-s["kn"])/s["uk"])**2 + ((a[:,1]-s["x0"])/s["ux"])**2
        return a[np.argsort(d,kind="stable")]
    l,h = coords(ls),coords(hs)
    if hs["cr"]>cr_threshold>=ls["cr"]:
        l=h
    elif ls["cr"]>cr_threshold>=hs["cr"]:
        h=l
    def make(s, a):
        out=[]
        for k,x in a:
            f=x**(-1/(s["n"]-1))
            out.append(dict(s,kn=abs(k),x0=x,f0=f,df0=abs(k)*f**s["n"]))
        return out
    return make(ls,l),make(hs,h)

def followup_config(source, factor=2., ref_fraction=.5, padding=2., *, injection_source=None):
    """Clip only the trailing out-of-band interval; keep the reference epoch."""
    s = source
    requested, tfft = s["dur"], factor*s["tfft"]
    if requested <= 0 or tfft <= 0 or s["maxf"] <= s["minf"]:
        raise ValueError("Invalid follow-up configuration")
    dur = band_limited_duration(s,requested,tfft)
    validate_heterodyne_window(s,dur)
    if injection_source is None:
        tt = phase_time(s,s["tstart"]+np.array([0.,dur]))
        lo,hi = frequency_track(tt,s["f0"],s["kn"],s["n"])
        minf = max(s["minf"],np.floor(lo)-padding)
        maxf = min(s["maxf"],np.ceil(hi)+padding)
    else:
        minf,maxf = s["minf"],s["maxf"]
    if maxf <= minf:
        raise HeterodyneWindowError("Empty follow-up band")
    step = 1/tfft/dur
    ref_offset = requested*ref_fraction
    return dict(minf=minf,maxf=maxf,dur=dur,df=1/tfft,tfft=tfft,
                ref_perc_time=ref_offset/dur,epoch=float(time_conversions.gps2mjd(
                    s["tstart"]+ref_offset)),n=s["n"],
                patch=s["ecl"] if injection_source is None else injection_source["ecl"],
                frenh=10,sd=np.array([-100*step,step,np.ceil((100*step-(-100*step))/step)]))


def heterodyne_short_sft(sft, source, gps, sample_dt):
    """Legacy cropped-SFT heterodyne, preserving the MATLAB phase clock."""
    z = np.asarray(sft, complex)
    mjd = time_conversions.gps2mjd(gps)
    t = ((mjd-source["pepoch"])*86400 + sample_dt*np.arange(z.size)
         + time_conversions.tdt2tdb(mjd))
    f = frequency_track(t,source["f0"],source["kn"],source["n"])
    phase = 2*np.pi*np.mod(np.cumsum(f-source["f0"])*np.r_[0.,np.diff(t)],1.)
    return np.fft.fft(np.fft.ifft(z)*np.exp(-1j*phase))


def rebuild_peakmap(masters, source, config, gps, science, threshold=2.5, *, injection_source=None):
    """Method-A master data -> heterodyned peakmap at given SFT starts.

    Explicit SFT starts and science weights are supplied by the segment
    selector, allowing data-selection and numerical regressions separately.
    Returns FFT/ASD intermediates in the MATLAB normalization.
    """
    validate_heterodyne_window(source,config["dur"])
    gps, science = np.asarray(gps).ravel(), np.asarray(science).ravel()
    if not gps.size or gps.size != science.size or np.any(np.diff(gps)<=0):
        raise ValueError("Expected unique SFT starts and one science weight each")
    tfft, lo, hi = config["tfft"], config["minf"], config["maxf"]
    if not np.all(complete_sft_mask(gps,source["tstart"],config["dur"],tfft)):
        raise ValueError("Reference contains SFTs outside the follow-up window; regenerate it")
    matches = {}
    for hdr, master in masters:
        h = SimpleNamespace(**hdr) if isinstance(hdr,dict) else hdr
        if tfft >= h.tbase:
            raise ValueError("This reconstruction requires master TFFT > follow-up TFFT")
        t, f, z, a, _ = FFTing.change_FFT_length(
            master,h,tfft,lo,hi,psd_method="ar")
        start,stop,*_ = FFTing.get_sft_sps_and_f_inds(lo,hi,len(f),1/tfft,1,1)
        freqs = f[start:stop]
        sample_dt = 1/(hi-lo)
        normd = np.sqrt(h.tsamplu/(tfft/h.tsamplu))
        injector = None if injection_source is None else MatlabPBHInjection(
            injection_source,source["tstart"],freqs,(lo,hi),h.tsamplu,source["det"])
        for i, tt in enumerate(t):
            j = np.searchsorted(gps,tt)
            if j >= gps.size or gps[j] != tt or j in matches:
                continue
            pre = z[start:stop,i]/np.sqrt(2)
            asd = a[start:stop,i]*normd*h.normw
            injected = pre
            if injector is not None:
                if np.any(z[:,i]):
                    injected = pre + injector.samples(tt)["sim"]
                    post = heterodyne_short_sft(injected,source,tt,sample_dt)
                else:
                    # MATLAB skips injection AND heterodyne for all-zero FFTs.
                    post = pre
            else:
                post = heterodyne_short_sft(pre,source,tt,sample_dt)
            matches[j] = (pre,injected,post,asd,normd*h.normw)
    if len(matches) != len(gps):
        raise ValueError(f"Only {len(matches)}/{len(gps)} SFTs covered by masters")
    pre,injected,post,asd,norm = (np.asarray(v) for v in zip(*(matches[i] for i in range(len(gps)))))
    power = np.divide(2*abs(post)**2*norm[:,None]**2,asd**2,
                      out=np.zeros_like(asd),where=asd>0)
    pt,pf,pp,index = pm.make_peakmap_from_spectrogram(
        gps,freqs,power.T,threshold,include_edges=True)
    it = np.repeat(np.arange(gps.size),np.diff(index))
    jf = np.searchsorted(freqs,pf)
    peaks = np.vstack((time_conversions.gps2mjd(pt),pf,pp,science[it],asd[it,jf]))
    basic = dict(tim=time_conversions.gps2mjd(gps)+tfft/86400,
                 freqs=freqs,index=np.asarray(index)+1)
    return dict(peaks=peaks,basic=basic,pre=pre,injected=injected,post=post,asd=asd,power=power)


def matlab_round(x):
    x = np.asarray(x)
    return np.copysign(np.floor(abs(x)+.5),x).astype(np.int64)


def residual_hough(peaks, config, *, science_weights=False):
    """Port of bsd_hough_LP (strip voting, tenfold frequency enhancement).

    Legacy noadapt counts every retained peak, even science-rejected ones.
    science_weights=True weights the votes consistently with the background.
    """
    p = np.asarray(peaks)
    p = p[:,np.isfinite(p[1])]
    dt = 86400*(p[0]-config["epoch"])
    df = config["df"]/config["frenh"]
    s0,ds,ns = config["sd"]
    sds = s0+np.arange(int(ns))*ds
    nf = int(np.ceil((config["maxf"]-config["minf"])/df))
    margin = int(np.ceil(np.max(abs(dt),initial=0)*np.max(abs(sds))/df))+100
    start = config["minf"]-margin*df
    half = int(matlab_round(config["frenh"]/2+.001))
    ff = (p[1]-start)/df-half
    tt = dt*ds/df
    weights = p[3] if science_weights else np.ones(p.shape[1])
    counts = np.empty((nf,len(sds)))
    for i, sd in enumerate(sds):
        j = matlab_round(ff-tt*(sd/ds))
        if np.any(j<0) or np.any(j>=nf+2*margin):
            raise ValueError("FH vote outside padded grid")
        a = np.bincount(j,weights=weights,minlength=nf+2*margin)
        a[2*half:] -= a[:-2*half].copy()
        counts[:,i] = np.cumsum(a)[margin:margin+nf]
    return config["minf"]+np.arange(nf)*df,sds,counts


def make_local_p0_map(peaks,basic,half_width=2.):
    """Weighted local occupancy per SFT, with actual Fourier frequencies."""
    # MAT files can store integer-valued frequency grids as unsigned integers.
    # Cast before subtraction to avoid wraparound in symmetric windows.
    f = np.asarray(basic["freqs"], dtype=float).ravel()
    index = np.asarray(basic["index"],dtype=int).ravel()-1
    occ = np.zeros((len(index)-1,len(f)))
    for i,(a,b) in enumerate(zip(index[:-1],index[1:])):
        pf = peaks[1,a:b]
        right = np.clip(np.searchsorted(f,pf),0,len(f)-1)
        left = np.maximum(right-1,0)
        j = np.where(abs(pf-f[left])<=abs(pf-f[right]),left,right)
        np.add.at(occ[i],j,peaks[3,a:b])
    win = abs(f[:,None]-f[None,:])<=half_width
    return occ@win/win.sum(axis=0)


def track_background(freqs,sds,basic,epoch,p0):
    """Local Bernoulli background along each residual FH track."""
    # MAT files can store integer-valued frequency grids as unsigned integers.
    # Cast before subtraction to avoid wraparound in symmetric windows.
    f = np.asarray(basic["freqs"], dtype=float).ravel()
    t = (np.asarray(basic["tim"]).ravel()-epoch)*86400
    if len(f)<2 or p0.shape!=(len(t),len(f)):
        raise ValueError("P0 shape or frequency grid mismatch")
    df = np.median(np.diff(f))
    mu,st,nvalid = [np.zeros((len(freqs),len(sds))) for _ in range(3)]
    for i,sd in enumerate(sds):
        track = freqs[None,:]+sd*t[:,None]
        valid = (track>=f[0])&(track<=f[-1])
        j = np.clip(matlab_round((track-f[0])/df),0,len(f)-1)
        p = np.where(valid,p0[np.arange(len(t))[:,None],j],0)
        mu[:,i] = p.sum(axis=0)
        st[:,i] = np.sqrt((p*(1-p)).sum(axis=0))
        nvalid[:,i] = valid.sum(axis=0)
    bad = (nvalid<.95*len(t))|(~np.isfinite(st))|(st<=0)
    mu[bad] = st[bad] = np.nan
    return mu,st,nvalid


def select_candidates(freqs,sds,counts,cr,source,config,quota=10):
    """MATLAB cut_gd2 physical interval and stable column-major CR ranking."""
    df = config["df"]
    sd0,step,_ = config["sd"]
    a,b = np.searchsorted(freqs,[source["f0"]-3*df,source["f0"]+3*df],side="right")-1
    a,b = np.clip([a,b],0,len(freqs)-1)
    c,d = np.clip(matlab_round((np.array([-3,3])*step-sd0)/step),0,len(sds)-1)
    local = cr[a:b+1,c:d+1]
    flat = local.ravel(order="F")
    good = np.flatnonzero(np.isfinite(flat))
    order = good[np.argsort(-flat[good],kind="stable")][:quota]
    x,y = np.unravel_index(order,local.shape,order="F")
    x,y = x+a,y+c
    ones = np.ones(len(x))
    # cut_gd2 resets the grid origin before x_gd2/x2_gd2 regenerate its axes.
    # Preserve this arithmetic order: a nominally zero residual fdot may
    # differ from the full-grid coordinate by a few floating-point ulps.
    local_f = freqs[a] + (x-a)*(df/config["frenh"])
    local_sd = (sd0+c*step) + (y-c)*step
    return np.vstack((local_f,ones*config["patch"][0],ones*config["patch"][1],
        local_sd,counts[x,y],cr[x,y],ones*config["n"],ones*step,
        ones*config["epoch"],ones*config["dur"],ones*df))


def followup_map(peaks,basic,source,config,*,science_weights=False):
    f,sd,counts = residual_hough(peaks,config,science_weights=science_weights)
    p0 = make_local_p0_map(peaks,basic)
    mu,st,nvalid = track_background(f,sd,basic,config["epoch"],p0)
    cr = (counts-mu)/st
    cand = select_candidates(f,sd,counts,cr,source,config)
    return dict(freqs=f,sds=sd,HM=counts,P0=p0,MU=mu,ST=st,NVALID=nvalid,
                CR=cr,cand2=cand,peaks=peaks)


def residual_coincidences(l,h,distance=3.):
    """11-row FH candidates. Legacy only supports same epoch (within TFFT)."""
    l,h = np.asarray(l).reshape(11,-1),np.asarray(h).reshape(11,-1)
    if l.shape[1] and h.shape[1]:
        if abs(86400*(l[8,0]-h[8,0]))>1/l[10,0]:
            raise ValueError("MATLAB FU does not support large shifts of 11-row candidates")
    l = l[:,np.argsort(l[0],kind="stable")]
    h = h[:,np.argsort(h[0],kind="stable")]
    ii,jj,ds = [],[],[]
    for i in range(l.shape[1]):
        if not h.shape[1]:
            break
        window=distance*l[10,i]
        left=max(0,np.searchsorted(h[0],l[0,i]-window,side="right")-1)
        right=min(h.shape[1]-1,np.searchsorted(h[0],l[0,i]+window,side="left"))
        j=np.arange(left,right+1)
        d=np.sqrt(((l[0,i]-h[0,j])/h[10,j])**2+((l[3,i]-h[3,j])/h[7,j])**2)
        good=d<=distance
        ii.extend([i]*int(good.sum())); jj.extend(j[good]); ds.extend(d[good])
    return dict(cand1=l[:,ii],cand2=h[:,jj],d=np.asarray(ds))


def evaluate_trial(l,h,ls,hs,ntrials,*,factor=2.,distance=3.,fap=.01):
    """Legacy FU veto decisions, including independently chosen CR maxima."""
    coin = residual_coincidences(l["cand2"],h["cand2"],distance)
    out = dict(coin=coin,veto=True,no_coin=not coin["d"].size,threshold=0.,
               Lcand=np.empty(0),Hcand=np.empty(0),nc_L_new=0.,nc_H_new=0.,
               reason="no coincidence")
    if out["no_coin"]:
        return out
    selected = []
    for c,s in ((coin["cand1"],ls),(coin["cand2"],hs)):
        mask = ((c[0]-s["f0"])/c[10])**2<=distance/2*factor
        if not np.any(mask):
            out["reason"]="too far"
            return out
        c = c[:,mask]
        selected.append(c[:,np.argmax(c[5])])
    lc,hc = selected
    thr = np.sqrt(2)*erfcinv(2*fap/(ntrials*len(l["freqs"])*len(l["sds"])))
    out.update(Lcand=lc,Hcand=hc,threshold=thr,reason="CR threshold")
    if (lc[5]+hc[5])/2<=thr:
        return out
    for det,c,s,r in (("L",lc,ls,l),("H",hc,hs,h)):
        p = r["peaks"]
        corr = p[1]-(p[0]-s["fepoch"])*86400*c[3]
        out["nc_"+det+"_new"] = p[3,abs(corr-c[0])<=lc[10]/2].sum()
    if out["nc_L_new"]<lc[4] or out["nc_H_new"]<hc[4]:
        out["reason"]="projection"
        return out
    out.update(veto=False,reason="survives")
    return out



def evaluate_injection_trial(l,h,ls,hs,*,factor=2.,distance=3.,cr_threshold=5.):
    """Single-trial injection-efficiency veto, not the real-search veto.

    Mirrors pbh_fu_injection_pair: restore physical spin-up before coincidence,
    require joint proximity, rank actual pairs by mean CR, no projection veto.
    Cross-grid retry and uncertainty scheduling are outside this function.
    """
    lc,hc = np.asarray(l["cand2"],float).reshape(11,-1).copy(),np.asarray(h["cand2"],float).reshape(11,-1).copy()
    if not np.any(lc):
        lc=lc[:,:0]
    if not np.any(hc):
        hc=hc[:,:0]
    lc[3] += ls["df0"]
    hc[3] += hs["df0"]
    coin = residual_coincidences(lc,hc,distance)
    out = dict(coin=coin,veto=True,no_coin=not coin["d"].size,threshold=0.,
               Lcand=np.empty(0),Hcand=np.empty(0),reason="no coincidence")
    if out["no_coin"]:
        return out
    a,b = coin["cand1"],coin["cand2"]
    keep = np.flatnonzero((((a[0]-ls["f0"])/a[10])**2<=distance/2*factor)
                          & (((b[0]-hs["f0"])/b[10])**2<=distance/2*factor))
    if not keep.size:
        out["reason"]="too far"
        return out
    i = keep[np.argmax((a[5,keep]+b[5,keep])/2)]
    veto = bool((a[5,i]+b[5,i])/2<=cr_threshold)
    out.update(Lcand=a[:,i],Hcand=b[:,i],threshold=cr_threshold,veto=veto,
               reason="CR threshold" if veto else "survives")
    return out


def injection_grid_scores(lmaps, hmaps, ls, hs, *, factor=2., distance=3.):
    """Best eligible physical-pair mean CR for every L/H template pairing."""
    n=len(ls)
    if not n or not (len(hs)==len(lmaps)==len(hmaps)==n):
        raise ValueError("Incomplete or unequal injection grids")
    scores=np.full((n,n),-np.inf)
    no_pair=np.zeros((n,n),bool)
    for i in range(n):
        for j in range(n):
            r=evaluate_injection_trial(lmaps[i],hmaps[j],ls[i],hs[j],
                        factor=factor,distance=distance,cr_threshold=-np.inf)
            no_pair[i,j]=r["no_coin"]
            if not r["veto"]:
                scores[i,j]=(r["Lcand"][5]+r["Hcand"][5])/2
    return scores,no_pair


def replay_injection_grid(scores, no_pair, cr_threshold=5.):
    """Production early exit and off-diagonal fallback from cached scores."""
    scores,no_pair=np.asarray(scores),np.asarray(no_pair,bool)
    n=len(scores)
    if not n or scores.shape!=(n,n) or no_pair.shape!=scores.shape:
        raise ValueError("Expected square nonempty grid")
    allvetos=np.ones(n,bool)
    no_coins=np.zeros(n,bool)
    evaluated=np.zeros(n,bool)
    passed=False
    for i in range(n):
        evaluated[i]=True
        no_coins[i]=no_pair[i,i]
        if scores[i,i]>cr_threshold:
            allvetos[i]=False
            passed=True
            break
    used_cross=not passed and n>1
    if used_cross:
        passed=bool(np.max(scores[~np.eye(n,dtype=bool)])>cr_threshold)
    return dict(passed=passed,allvetos=allvetos,no_coins=no_coins,
                evaluated=evaluated,used_cross=used_cross)


def followup_injection_grid(ls,hs,load_peakmap,*,injection_source,factor=2.,
                            uncertainty=True,cr_threshold=5.,distance=3.):
    """Evaluate the injection grid using a loader that reinjects/heterodynes.

    The loader has the same contract as followup_pair. All maps are evaluated
    for diagnostics; the scheduler reports the production early-exit outcome.
    """
    lt,ht=injection_uncertainty_trials(ls,hs,uncertainty,cr_threshold=cr_threshold)
    maps=[]
    for det,trials in (("L",lt),("H",ht)):
        mm=[]
        for s in trials:
            try:
                cfg=followup_config(s,factor,injection_source=injection_source)
                p,b=load_peakmap(det,s,cfg)
                mm.append(followup_map(p,b,s,cfg))
            except HeterodyneWindowError:
                mm.append(dict(cand2=np.empty((11,0))))
        maps.append(mm)
    scores,no_pair=injection_grid_scores(*maps,lt,ht,factor=factor,distance=distance)
    return dict(scores=scores,no_pair=no_pair,
                **replay_injection_grid(scores,no_pair,cr_threshold))

def followup_pair(ls,hs,load_peakmap,*,factor=2.,uncertainty=True,science_weights=False):
    """Run all uncertainty points; loader(detector,source,config) returns
    (peaks,basic). This separates the numerical FU from SFDB I/O and flags.
    """
    ltr,htr = uncertainty_trials(ls,uncertainty),uncertainty_trials(hs,uncertainty)
    if len(ltr)!=len(htr):
        raise ValueError("Unequal uncertainty grids")
    results = []
    for l,h in zip(ltr,htr):
        maps = []
        try:
            for det,s in (("L",l),("H",h)):
                cfg = followup_config(s,factor)
                p,b = load_peakmap(det,s,cfg)
                maps.append(followup_map(p,b,s,cfg,science_weights=science_weights))
        except HeterodyneWindowError as exc:
            empty = dict(cand2=np.empty((11,0)))
            result = evaluate_trial(empty,empty,l,h,len(ltr),factor=factor)
            result["reason"] = str(exc)
            results.append(result)
            continue
        results.append(evaluate_trial(*maps,l,h,len(ltr),factor=factor))
    return results


def prepare_followup_candidates(l,h,t_l,t_h,band,*,cr_threshold=5.,cr_abs_max=100.,
                                line_bands=None):
    """Initial mean-CR selection (analyze_pbh_coins) and optional line veto.

    line_bands is {"L": (N,2), "H": (M,2)} of run-specific vetoed frequency
    intervals. None reproduces veto_flag=0, not a claim of line cleanliness.
    Returns source pairs and a mask on the original coincidence pairs.
    """
    l,h = np.asarray(l).reshape(17,-1),np.asarray(h).reshape(17,-1)
    if l.shape!=h.shape:
        raise ValueError("Expected paired detector candidate records")
    t_l,t_h = (np.broadcast_to(t,(l.shape[1],)) for t in (t_l,t_h))
    crl,crh=l[5],h[5]
    keep=(np.isfinite(crl)&np.isfinite(crh)&(crl!=0)&(crh!=0)
          &(abs(crl)<cr_abs_max)&(abs(crh)<cr_abs_max)&((crl+crh)/2>=cr_threshold))
    sources=[]
    for i in np.flatnonzero(keep):
        ls=source_from_candidate(l[:,i],t_l[i],band,"L")
        hs=source_from_candidate(h[:,i],t_h[i],band,"H")
        if line_bands is not None:
            hits=[]
            for det,s in (("L",ls),("H",hs)):
                bands=np.asarray(line_bands[det],float).reshape(-1,2)
                df=1/s["tfft"]
                hits.append(np.any((s["f0"]>=bands[:,0]-df)&(s["f0"]<=bands[:,1]+df)))
            if any(hits):
                # Monotone Newtonian track: solve for the crossing of
                # f0+df without extrapolating past coalescence.
                df=1/ls["tfft"]
                k=ls["kn"]
                cross=((ls["f0"]**(1-ls["n"])-(ls["f0"]+df)**(1-ls["n"]))
                       /((ls["n"]-1)*k)) if k else np.inf
                times=np.arange(int(np.floor(ls["dur"]/(ls["tfft"]/2)))+1)*ls["tfft"]/2
                if np.mean(times<cross)>.3:
                    keep[i]=False
                    continue
        sources.append((ls,hs))
    return sources,keep


def followup_batch(source_pairs,load_peakmap,*,factor=2.,uncertainty=True,
                   science_weights=False):
    """Process a batch and return decisions for every source/trial.

    A loader failure propagates; absent data must not silently be reported
    as a scientific veto. Production file discovery/checkpointing belongs
    to the calling search driver.
    """
    results=[followup_pair(l,h,load_peakmap,factor=factor,uncertainty=uncertainty,
                           science_weights=science_weights) for l,h in source_pairs]
    allvetos=np.asarray([[r["veto"] for r in pair] for pair in results],dtype=bool)
    no_coins=np.asarray([[r["no_coin"] for r in pair] for pair in results],dtype=bool)
    return dict(allvetos=allvetos,no_coins=no_coins,
                sources_surviving=np.any(~allvetos,axis=1) if results else np.empty(0,dtype=bool),
                trials=results)

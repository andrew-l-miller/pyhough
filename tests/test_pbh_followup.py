import numpy as np
from pyhough import pbh_followup as fu, time_conversions


def source():
    f0,n,k = 100.,11/3,1e-10
    epoch = float(time_conversions.gps2mjd(1368983715+157))
    return dict(f0=f0,n=n,kn=k,df0=k*f0**n,x0=f0**(1-n),
                ux=1e-8,uk=1e-12,dur=314.,tfft=.5,tstart=1368983715,
                pepoch=epoch,fepoch=epoch,ecl=[0,0],minf=71,maxf=169)


def test_uncertainty_and_config():
    s = source()
    trials = fu.uncertainty_trials(s)
    assert len(trials)==9
    assert np.isclose(trials[4]["f0"],s["f0"])
    cfg=fu.followup_config(s)
    assert cfg["tfft"]==1 and cfg["epoch"]==s["pepoch"]
    assert cfg["minf"]<s["f0"]<cfg["maxf"]


def test_heterodyne_removes_newtonian_chirp():
    s=source()
    gps=s["tstart"]+100
    mjd=time_conversions.gps2mjd(gps)
    dt=.01
    t=(mjd-s["pepoch"])*86400+dt*np.arange(100)+time_conversions.tdt2tdb(mjd)
    f=fu.frequency_track(t,s["f0"],s["kn"],s["n"])
    phase=2*np.pi*np.mod(np.cumsum(f-s["f0"])*np.r_[0.,np.diff(t)],1)
    z=np.fft.fft(np.exp(1j*(phase+2*np.pi*20*np.arange(100)*dt)))
    corrected=fu.heterodyne_short_sft(z,s,gps,dt)
    assert np.argmax(abs(corrected))==20
    np.testing.assert_allclose(abs(corrected[20]),100,atol=1e-10)
    np.testing.assert_allclose(np.delete(corrected,20),0,atol=1e-10)


def test_map_local_background_and_recovery():
    s=source()
    cfg=fu.followup_config(s)
    times=cfg["epoch"]+np.arange(-30,31)/86400
    f=np.arange(cfg["minf"],cfg["maxf"])
    # Strong monochromatic residual across all SFTs, with a separate
    # noise peak. Use an explicit science weight for each SFT.
    p=np.vstack((np.repeat(times,2),np.tile([100.,102.],len(times)),
                 np.full(len(times)*2,5.),np.ones(len(times)*2),
                 np.ones(len(times)*2)))
    basic=dict(tim=times+1/86400,freqs=f,index=np.arange(len(times)+1)*2+1)
    r=fu.followup_map(p,basic,s,cfg)
    assert r["cand2"].shape==(11,10)
    assert np.max(r["HM"])>=len(times)
    assert np.all((r["P0"]>=0)&(r["P0"]<=1))
    assert abs(r["cand2"][0,0]-s["f0"])<=1
    # Compare a direct expected occupancy at 100 Hz.
    i=np.where(f==100)[0][0]
    assert np.isclose(r["P0"][0,i],2/np.sum(abs(f-100)<=2))


def test_veto_branches_and_projection():
    s=source()
    epoch=s["pepoch"]
    t=epoch+np.arange(20)/86400
    peaks=np.vstack((t,np.full(20,100.),np.full(20,6.),
                     np.ones(20),np.ones(20)))
    c=np.array([[100,0,0,0,20,12,11/3,.01,epoch,314,1]]).T
    r=dict(cand2=c,peaks=peaks,freqs=np.arange(80,121),sds=np.arange(201))
    result=fu.evaluate_trial(r,r,s,s,9)
    assert not result["veto"] and result["nc_L_new"]==20
    low=c.copy(); low[5]=1
    assert fu.evaluate_trial(dict(r,cand2=low),dict(r,cand2=low),s,s,9)["reason"]=="CR threshold"
    diff=c.copy(); diff[0]+=10
    assert fu.evaluate_trial(r,dict(r,cand2=diff),s,s,9)["no_coin"]
    assert fu.evaluate_trial(dict(r,peaks=peaks[:,:10]),r,s,s,9)["reason"]=="projection"


def test_prepare_coarse_candidates_and_line_veto():
    s=source()
    c=np.array([s["x0"],0,0,s["kn"],20,6,s["n"],s["uk"],s["pepoch"],
                s["dur"],1/s["tfft"],0,s["ux"],s["f0"],s["df0"],0,0])
    l=np.column_stack((c,c,c))
    h=l.copy()
    h[5,1]=1
    h[5,2]=101
    pairs,keep=fu.prepare_followup_candidates(l,h,s["tstart"],s["tstart"],[71,169])
    np.testing.assert_array_equal(keep,[True,False,False])
    assert len(pairs)==1
    pairs,keep=fu.prepare_followup_candidates(l,h,s["tstart"],s["tstart"],[71,169],
                                          line_bands={"L":[[99,101]],"H":[]})
    assert len(pairs)==0 and not np.any(keep)


def test_legacy_and_science_weighted_hough():
    s=source()
    cfg=fu.followup_config(s)
    t=cfg["epoch"]
    p=np.array([[t,t],[100,100],[5,5],[1,1e-20],[1,1]])
    _,_,legacy=fu.residual_hough(p,cfg)
    _,_,weighted=fu.residual_hough(p,cfg,science_weights=True)
    assert np.max(legacy)==2
    assert np.max(weighted)==1


def test_local_background_unsigned_mat_frequency_grid():
    """MATLAB v7 may compact integral Fourier frequencies to uint8."""
    s = source()
    cfg = fu.followup_config(s)
    t = cfg["epoch"] + np.arange(-30,31)/86400
    f = np.arange(cfg["minf"],cfg["maxf"],dtype=float)
    p = np.vstack((np.repeat(t,2),np.tile([100.,102.],len(t)),
                   np.full(len(t)*2,5.),np.ones(len(t)*2),
                   np.ones(len(t)*2)))
    basic = dict(tim=t+1/86400,freqs=f,index=np.arange(len(t)+1)*2+1)
    reference = fu.followup_map(p,basic,s,cfg)
    for dtype in (np.uint8,np.uint16,np.int16):
        compact = dict(basic,freqs=f.astype(dtype),
                       index=basic["index"].astype(np.uint16))
        actual = fu.followup_map(p,compact,s,cfg)
        for key in ("P0","MU","ST","NVALID","CR","cand2"):
            np.testing.assert_array_equal(actual[key],reference[key])
    i = np.where(f==100)[0][0]
    assert np.isclose(reference["P0"][0,i],2/np.sum(abs(f-100)<=2))


def test_candidate_coordinates_use_matlab_cropped_grid_origin():
    """A residual fdot of zero may be nonzero after MATLAB cut_gd2."""
    s = source()
    cfg = fu.followup_config(s)
    step = 1/206
    cfg["sd"] = np.array([-100*step,step,200])
    freqs = cfg["minf"]+np.arange(int((cfg["maxf"]-cfg["minf"])*10))/10
    sds = cfg["sd"][0]+np.arange(200)*step
    ix = np.argmin(abs(freqs-s["f0"]))
    counts = np.zeros((len(freqs),len(sds)))
    cr = np.full_like(counts,np.nan)
    counts[ix,100] = 20
    cr[ix,100] = 12
    cand = fu.select_candidates(freqs,sds,counts,cr,s,cfg,quota=1)
    expected = (cfg["sd"][0]+97*step)+3*step
    assert sds[100]==0. and expected!=0.
    assert cand[3,0]==expected
    assert cand[4,0]==20 and cand[5,0]==12


def test_injected_followup_uses_full_band_and_physical_pair_veto():
    s = source()
    truth = dict(ecl=[12,34])
    cfg = fu.followup_config(s, injection_source=truth)
    assert (cfg["minf"],cfg["maxf"]) == (71,169)
    assert cfg["patch"] == truth["ecl"]
    c = np.array([[100,0,0,0,20,12,11/3,.01,s["pepoch"],314,1]]).T
    r = dict(cand2=c)
    result = fu.evaluate_injection_trial(r,r,s,s,cr_threshold=5)
    assert not result["veto"]
    assert result["Lcand"][3] == s["df0"]
    assert c[3,0] == 0
    assert fu.evaluate_injection_trial(r,r,s,s,cr_threshold=12)["veto"]
    h = dict(s,df0=s["df0"]+1.)
    assert fu.evaluate_injection_trial(r,r,s,h)["no_coin"]


def test_injection_grid_order_and_borrowing():
    l=dict(source(),cr=4.,det="L")
    h=dict(source(),cr=8.,det="H")
    h["x0"]+=2*h["ux"]
    lt,ht=fu.injection_uncertainty_trials(l,h)
    assert len(lt)==len(ht)==9
    assert lt[0]["x0"]==ht[0]["x0"]==h["x0"]
    assert all(a["x0"]==b["x0"] and a["kn"]==b["kn"] for a,b in zip(lt,ht))
    assert lt[0]["det"]=="L" and ht[0]["det"]=="H"


def test_injection_grid_cross_only_recovery_and_early_exit():
    s=source()
    def r(f,cr):
        return dict(cand2=np.array([[f,0,0,0,20,cr,11/3,.01,s["pepoch"],314,1]]).T)
    # L0 matches H1 and L1 matches H0: neither diagonal pair is coincident.
    ls=[dict(s,f0=100),dict(s,f0=110)]
    hs=[dict(s,f0=110),dict(s,f0=100)]
    scores,no_pair=fu.injection_grid_scores([r(100,8),r(110,7)],
                                            [r(110,7),r(100,8)],ls,hs)
    np.testing.assert_array_equal(no_pair,[[True,False],[False,True]])
    np.testing.assert_array_equal(scores,[[-np.inf,8],[7,-np.inf]])
    out=fu.replay_injection_grid(scores,no_pair,5)
    assert out["passed"] and out["used_cross"] and out["allvetos"].all()
    assert not fu.replay_injection_grid(scores,no_pair,8)["passed"]
    out=fu.replay_injection_grid(np.array([[6.,8],[7,9]]),np.zeros((2,2),bool),5)
    assert out["passed"] and not out["used_cross"]
    np.testing.assert_array_equal(out["evaluated"],[True,False])


def test_band_clipping_and_full_duration():
    s=source()
    s["kn"]=1/((s["n"]-1)*s["f0"]**(s["n"]-1)*300)
    s["df0"]=s["kn"]*s["f0"]**s["n"]
    assert fu.followup_config(s)["dur"]==s["dur"]
    assert fu.followup_config(s,injection_source=s)["dur"]==s["dur"]
    s["kn"]=1/((s["n"]-1)*s["f0"]**(s["n"]-1)*40)
    s["df0"]=s["kn"]*s["f0"]**s["n"]
    cfg=fu.followup_config(s)
    injected_cfg=fu.followup_config(s,injection_source=s)
    assert 157<cfg["dur"]<197
    assert cfg["dur"]==injected_cfg["dur"]
    assert cfg["epoch"]==injected_cfg["epoch"]==s["pepoch"]
    np.testing.assert_allclose(cfg["ref_perc_time"]*cfg["dur"],157.)
    assert cfg["sd"][1]==1/(cfg["dur"]*cfg["tfft"])
    # Unequal detector clipping must not shift the common Hough epoch.
    h=dict(s,kn=s["kn"]/2,df0=s["df0"]/2)
    hcfg=fu.followup_config(h)
    assert hcfg["dur"]>cfg["dur"] and hcfg["epoch"]==cfg["epoch"]
    # No usable SFT before band exit; do not read data.
    s["pepoch"]=time_conversions.gps2mjd(s["tstart"]-40)
    s["fepoch"]=s["pepoch"]
    np.testing.assert_raises(fu.HeterodyneWindowError,fu.followup_config,s)
    def forbidden_loader(*args):
        raise AssertionError("Invalid template must not read data")
    result=fu.followup_pair(s,s,forbidden_loader,uncertainty=False)[0]
    assert result["veto"] and result["no_coin"]
    result=fu.followup_injection_grid(s,s,forbidden_loader,
                                      injection_source=s,uncertainty=False)
    assert not result["passed"] and result["no_coins"].all()


def test_actual_sft_samples_cross_coalescence():
    s=source()
    s["pepoch"]=time_conversions.gps2mjd(s["tstart"])
    s["kn"]=1/((s["n"]-1)*s["f0"]**(s["n"]-1)*.5)
    assert np.all(np.isfinite(fu.heterodyne_short_sft(
        np.ones(10,complex),s,s["tstart"],.01)))
    np.testing.assert_raises(fu.HeterodyneCoalescenceError,
        fu.heterodyne_short_sft,np.ones(100,complex),s,s["tstart"],.01)

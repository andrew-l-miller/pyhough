"""Search-level tests using SFDB09 files, Gaussian strain noise and real pyhough routines."""
import os
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy import stats, optimize
from pyhough import signal_simulations as sim
from create_sfdbs.read_sfdb import sfdb_read_an_FFT
from pyhough import FFTing, cand_sel, gfh, hm, inject, physics, pm, time_conversions
from pyhough import provider_injections as providers

THRESHOLD = 2.5
CR_MIN = 5.
DIST_MAX = 3.
# Matches sub_whitenoise's default: one-sided ASD is sqrt(2)*ampnoise.
AMP_NOISE = 7.94e-24
ASD = np.sqrt(2.) * AMP_NOISE
FS = 512
GPS = 1370000000
CW_TFFT = 64.
CW_DUR = 8192.
# Fixed sky/orientation, real H1 sidereal response; analytic Doppler when requested.
SOURCE = inject.Source(0., 0., 0., 1.)


def note(request, label, *lines):
    request.node.user_properties.append(("pipeline_note", (label, list(lines))))


@pytest.fixture(scope="module")
def antenna():
    ant = inject.ligoh()
    return (
        np.real(inject.sidereal_lf_series(0., 0., 0., 0., ant, 10000)),
        np.real(inject.sidereal_lf_series(0., 0., 0., 45., ant, 10000)),
    )


def bound(provider, antenna, vs=None):
    return providers.Injection(provider, providers.InjContext(SOURCE, *antenna, vs))


def local_template():
    """Read only a header and stored SPS from the first suitable local SFDB.
    Source data are never altered; the controlled test SFDBs are always temporary.
    """
    roots = [Path.home() / "Desktop/sfdbs/O4/H", Path.home() / "Desktop/sfdbs"]
    env = os.environ.get("PYHOUGH_SFDB_DIR")
    if env == "synthetic":
        return GPS, None, "forced synthetic"
    if env:
        roots = [Path(env).expanduser()]
    for root in roots:
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else sorted(root.rglob("*.SFDB09"))
        for path in candidates[:10]:
            try:
                with path.open("rb") as f:
                    h, _, sps, _ = sfdb_read_an_FFT(f, want_sft=False)
                if h == 0 or h.gps_sec <= 0 or not np.any(np.asarray(sps) > 0):
                    continue
                fr = h.firstfrind * h.deltanu + np.arange(len(sps)) * h.red * h.deltanu
                return h.gps_sec, (fr, np.asarray(sps, float)), path.name
            except (OSError, EOFError, ValueError, TypeError, OverflowError):
                continue
    return GPS, None, "synthetic (no readable local SFDB)"


def write_sfdb(path, gps, tbase, duration, local_sps, seed, psd_method="median"):
    """Write the little-endian format read by gwosc-cw sfdb_read_an_FFT."""
    rng = np.random.default_rng(seed)
    nfft = int(tbase * FS)
    ns = nfft // 2
    dt, df = 1. / FS, 1. / tbase
    normd, normw = np.sqrt(dt / nfft), 1.
    fr = np.arange(ns) * df
    # Local AR spectral shape where it fully covers the analysis band;
    # scale to the same fixed ASD so pass criteria do not depend on detector epoch.
    shape = None
    if local_sps is not None:
        lf, ls = local_sps
        good = np.isfinite(ls) & (ls > 0)
        if good.sum() > 2 and lf[good][0] <= 65 and lf[good][-1] >= 175:
            vals = np.interp(fr, lf[good], ls[good])
            ref = np.median(vals[(fr >= 65) & (fr <= 175)])
            if ref > 0:
                shape = vals / ref
    with path.open("wb") as out:
        def pack(fmt, *values):
            out.write(struct.pack("<" + fmt, *values))
        for i in range(int(np.ceil(duration / (tbase/2)))):
            # Same complex Gaussian convention as FFTing.sub_whitenoise.
            noise = (rng.standard_normal(ns) + 1j*rng.standard_normal(ns)) * (
                AMP_NOISE / (normd * normw * np.sqrt(2.))
            )
            if shape is not None:
                noise *= shape
                sps = ASD * shape
            else:
                sps = (FFTing.USE_reestimate_pow_spec(noise, df, normd, normw)
                       if psd_method == "ar" else FFTing.running_median_asd(noise, normd, normw))
            stamp = int(gps + i*tbase/2)
            pack("diiidii", 1., 1, stamp, 0, tbase, 0, ns)
            pack("iiffdii", 1, 0, 0., 0., float(time_conversions.gps2mjd(stamp)), i+1, 0)
            pack("ffddd", normd, normw, 0., dt, df)
            pack("dddddd", 0., 0., 0., 0., 0., 0.)
            pack("iddddfffiii", 0, 0., 0., 0., 0., 0., 0., 0., 0, 0, 0)
            np.array([ASD], dtype="<f4").tofile(out)  # tps (red=1)
            np.asarray(sps, dtype="<f4").tofile(out)
            np.asarray(noise, dtype="<c8").tofile(out)
    return path, "local AR SPS shape" if shape is not None else "synthetic running median SPS"


@pytest.fixture(scope="module")
def sfdbs(tmp_path_factory):
    gps, local_psd, name = local_template()
    root = tmp_path_factory.mktemp("sfdb")
    short, short_psd = write_sfdb(root/"transient.SFDB09", gps, 8., 2000., None, 42)
    cw, cw_psd = write_sfdb(root/"cw.SFDB09", gps, CW_TFFT, CW_DUR, local_psd, 43)
    return short, cw, name, cw_psd


def records(path):
    with path.open("rb") as f:
        while True:
            h, _, sps, sft = sfdb_read_an_FFT(f)
            if h == 0:
                return
            yield h, sps, sft


def transient_spectrogram(path, tfft, duration, band, source=None, seed=101, white_noise=False, psd_method="median"):
    # Use the actual shortened-FFT pipeline (running median by default).
    # Optional white_noise reproduces the production replacement mode.
    # Gaps are preserved by change_FFT_length.
    state = np.random.get_state()
    np.random.seed(seed)
    times, cols = [], []
    try:
        for i, (h, _, sft) in enumerate(records(path)):
            if i == 0:
                start = h.gps_sec
            if h.gps_sec >= start + duration:
                break
            ts, freqs, _, _, power = FFTing.change_FFT_length(
                sft, h, tfft, *band, inj_provider=source, num_orig_FFT=i,
                band=True, white_noise=white_noise, psd_method=psd_method,
            )
            times.extend(ts)
            cols.append(power)
    finally:
        np.random.set_state(state)
    times = np.asarray(times)
    take = times < start + duration
    return times[take], freqs, np.concatenate(cols, axis=1)[:, take]


def cw_spectrogram(path, source=None):
    """Same full-SFT injection/SPS normalization convention as run_cw_injection."""
    times, cols = [], []
    for i, (h, sps, sft) in enumerate(records(path)):
        if i == 0:
            start = h.gps_sec
        t = np.arange(h.nsamples) * 2*h.tsamplu
        if source is not None:
            a, f = source(t + h.gps_sec-start, i)
            st = time_conversions.gmst(time_conversions.gps2mjd(h.gps_sec))
            st = st + h.tsamplu * (86400./86164.09053083288) * np.arange(len(t))/3600.
            ix = np.mod(np.floor(st*9999/24.+.5).astype(int),9999)
            ctx = source.ctx
            phase = inject.phase_from_frequency(t, f)
            sig = a*(ctx.source.Hp()*ctx.sid1[ix]+ctx.source.Hc()*ctx.sid2[ix])*np.exp(1j*phase)
            sft = inject.inject_sig_into_sft(sig,sft,1.)
        norm = h.normd*h.normw*np.sqrt(2.)
        noise = np.repeat(sps.astype(float), h.red)/norm
        fr = np.arange(h.nsamples)*h.deltanu
        take = (fr >= 110.) & (fr <= 165.)
        power = np.divide(abs(sft.astype(complex))**2, noise**2,
                          out=np.zeros_like(noise), where=noise>0)
        cols.append(power[take])
        times.append(h.gps_sec)
    return np.asarray(times), fr[take], np.column_stack(cols)


def peaks(data):
    ts, fr, s = data
    pt, pf, pp, index = pm.make_peakmap_from_spectrogram(ts, fr, s, THRESHOLD)
    p0 = pm.calc_p0_empirical(np.ones(len(pf)), index, len(fr)-2)
    return pt, pf, pp, index, p0


def gfh_search(data, tfft, n, gridk, duration):
    ts, fr, _ = data
    pt,pf,pp,_,p0 = peaks(data)
    epoch = time_conversions.gps2mjd(ts[0]+duration/2)
    job = gfh.make_hm_job_struct(fr[0],fr[-1],tfft,duration,n,.5,gridk,epoch)
    hmap,info = gfh.LongT_GENERALIZED_fasthough_nonuni(
        np.vstack([time_conversions.gps2mjd(pt),pf,pp]),job)
    mu,sd = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        info["gridx"],gridk,n,tfft,
        {"tim":time_conversions.gps2mjd(ts),"freq_band":(fr[0],fr[-1]),"freqs":fr[1:-1]},
        epoch,p0)
    cr = np.divide(hmap-mu.T,sd.T,out=np.full(hmap.shape,-np.inf),where=sd.T>0)
    return cr, hmap, info, mu.T, sd.T


def selected(cr, info, truth_x, truth_k):
    # Select across both x and k before consulting the injection coordinates.
    n = info["n"]
    bounds = np.array([info["minf"],info["maxf"]])
    bounds = np.log(bounds) if n == 1 else bounds**(1-n)
    x = np.asarray(info["gridx"])
    mask = (x >= bounds.min()) & (x <= bounds.max())
    total = int(mask.sum()*len(info["gridk"]))
    quota = max(1, int(.01*total))
    candidates, meta = cand_sel.select_cands_2d(
        cr.T, info, quota, candidates_per_patch=4, min_sep=2)
    info["candidate_report"] = (
        f"2D grid {mask.sum()} x {len(info['gridk'])} | quota={quota} | "
        f"selected={meta['ncand']} | CR > {CR_MIN:g}: {np.sum(candidates[5]>CR_MIN)}")
    assert candidates.shape[1], "No selected candidates"
    significant = candidates[:, candidates[5] > CR_MIN]
    if significant.shape[1] == 0:
        loudest = candidates[:, [np.argmax(candidates[5])]]
        _, best, distance, _, _ = cand_sel.coin_inj_cand(
            loudest, truth_x, truth_k, coin_dist=DIST_MAX)
        return False, best, distance
    found, best, distance, _, _ = cand_sel.coin_inj_cand(
        significant, truth_x, truth_k, coin_dist=DIST_MAX)
    return found, best, distance


def gfh_recovery(request, data, tfft, duration, n, k, f0, gridk, h0, title, mc=None,
                 expected_f=None):
    cr, counts, info, mu, sd = gfh_search(data,tfft,n,gridk,duration)
    info.update(MU=mu.T, ST=sd.T)
    if expected_f is None:
        expected_x = float(physics.shift_x0_by_time(physics.get_x0_from_f0(f0,n),k,duration/2,n))
        expected_f = float(physics.get_f0_from_x0(expected_x,n))
    else:
        expected_x = float(physics.get_x0_from_f0(expected_f,n))
    found,best,dist = selected(cr,info,expected_x,k)
    rec_f,rec_k = best[13],best[3]
    inj = (f"n={n:.6g}, h0={h0:.2e}, TFFT={tfft:g} s, dur={duration:g} s, "
           f"f_start={f0:.5f} Hz, f_ref={expected_f:.5f} Hz, k={k:.5e}")
    rec = f"f_ref={rec_f:.5f} Hz, k={rec_k:.5e}"
    if mc is not None:
        inj += f", Mc={mc:.5f} Msun"
        rec += f", Mc={float(physics.calc_mc_with_k(rec_k)):.5f} Msun"
    note(request,title, "INJECT  "+inj, ("RECOVER " if found else "MISS    ")+rec,
         f"CR={best[5]:.2f} | distance={dist:.2f} bins", info["candidate_report"])
    assert best[5] > CR_MIN
    assert found and dist <= DIST_MAX
    ik = np.argmin(abs(gridk-rec_k))
    ix = np.argmin(abs(info["gridx"]-best[0]))
    return (rec_f,rec_k,counts[ik,ix],best[15],best[16],best[5],dist)


def fh_search(data, duration, vs=None, tfft=CW_TFFT, grid=None, diagnostics=None):
    ts,fr,_ = data
    pt,pf,_,index,p0 = peaks(data)
    if vs is not None:
        pf = np.asarray(pm.remove_doppler_from_peakmap(pt,pf,index,np.array([1.,0.,0.]),vs.T,len(ts)))
    df = 1./tfft
    dfdot = df/duration
    if grid is None:
        grid = np.arange(-12,13)*dfdot
    # FH runner uses an origin at the minimum peak frequency.
    ref = ts[0]+duration/2
    counts = hm.hfdf_hough(pt,pf,tfft,grid,ref)
    fs = pf.min()+np.arange(counts.shape[1])*df
    # Full time coverage for pixels away from the search-band boundaries.
    interior = (fs > fr[0]+1.) & (fs < fr[-1]-1.)
    mu,sd = p0.sum(), np.sqrt(np.sum(p0*(1-p0)))
    cr = (counts-mu)/sd
    if diagnostics is not None:
        diagnostics.update(mu=float(mu), sigma=float(sd))
    return cr,counts,fs,grid,interior


@pytest.fixture(scope="module")
def noise_data(sfdbs):
    short,cw,_,_ = sfdbs
    return transient_spectrogram(short,4.,2000.,(100.,150.)),cw_spectrogram(cw)


def distribution(values, kind):
    values = np.asarray(values)
    mean,std = values.mean(),values.std()
    # KS distance is an effect-size check, not a p-value (pixels correlated and
    # Hough counts discrete). Exponential test uses unstandardized power.
    ks = stats.kstest(values.ravel(), kind).statistic
    return mean,std,ks


@pytest.mark.parametrize("mode",["short median","stored CW","white replacement"])
def test_spectrogram_noise_exponential(mode,noise_data,sfdbs,request):
    short,_,origin,psd_mode = sfdbs
    if mode == "white replacement":
        data = transient_spectrogram(short,4.,2000.,(100.,150.),white_noise=True)
    else:
        data = noise_data[0 if mode == "short median" else 1]
    mean,std,ks = distribution(data[2],"expon")
    note(request,mode,f"{origin} | Gaussian data | ASD={ASD:.2e} strain/sqrt(Hz)",
         f"Power mean={mean:.3f}, std={std:.3f}, KS distance={ks:.3f} (Exp(1))")
    assert abs(mean-1)<.15 and abs(std-1)<.20 and ks<.10


def test_gfh_noise_cr_normal(noise_data,request):
    data,_ = noise_data
    gridk = np.linspace(0.,.009/125.**3,25)
    cr,_,info,mu,sd = gfh_search(data,4.,3.,gridk,2000.)
    f = np.asarray(physics.get_f0_from_x0(info["gridx"],3.),float)
    values=cr[:,(f>110)&(f<140)]
    values=values[np.isfinite(values)]
    mean,std,ks=distribution(values,"norm")
    note(request,"GFH noise background",f"CR mean={mean:.3f}, std={std:.3f}, KS distance={ks:.3f} (N(0,1))")
    assert abs(mean)<.20 and abs(std-1)<.23 and ks<.12


def test_fh_noise_number_count_normal(noise_data,request):
    _,data=noise_data
    cr,counts,_,_,interior=fh_search(data,CW_DUR)
    x=counts[:,interior]
    values=cr[:,interior]
    mean,std,ks=distribution(values,"norm")
    note(request,"FH noise background",
         f"Count mean={x.mean():.2f}, std={x.std():.2f}; standardized mean={mean:.3f}, std={std:.3f}, KS={ks:.3f}")
    assert abs(mean)<.20 and abs(std-1)<.23 and ks<.12


@pytest.mark.parametrize("n",[1.,3.,5.,7.],ids=["n=1","n=3","n=5","n=7"])
def test_neutron_star_gfh(n,sfdbs,antenna,request):
    neutron_star_search(n,sfdbs[0],antenna,request)


def neutron_star_search(n,short,antenna,request,psd_method="median"):
    f0,fdot,h0=130.13,-.006,1.6e-23
    if n in (1.,5.):
        h0 *= 2.
    k=abs(fdot)/f0**n
    duration,tfft=2000.,4.
    # Search a finite physical interval of spin-down magnitudes; spacing
    # limits the track drift between adjacent templates to one Fourier bin.
    dk=(1/tfft)/(duration*150.**n)
    gridk=np.arange(.003/130.**n,.009/130.**n+dk,dk)
    p=bound(providers.provider_power_law(f0,n,h0,k=k),antenna)
    data=transient_spectrogram(short,tfft,duration,(100.,150.),p,psd_method=psd_method)
    return gfh_recovery(request,data,tfft,duration,n,k,f0,gridk,h0,"Neutron-star GFH")


def search_files():
    """Use one H1 directory. An explicitly requested path must work."""
    setting = os.environ.get("PYHOUGH_SFDB_DIR")
    if setting == "synthetic":
        return []
    root = (Path(setting).expanduser() if setting else
            Path.home() / "Desktop/sfdbs/O4/H")
    paths = [root] if root.is_file() else sorted(root.glob("*.SFDB09"))
    if setting and not paths:
        pytest.fail(f"No SFDB09 files at {root}")
    return paths


def live_records(paths):
    # Use GPS offsets throughout, so a missing record never compresses time.
    last = None
    for path in paths:
        for h, sps, sft in records(path):
            gps = h.gps_sec + h.gps_nsec * 1.e-9
            if last is not None and gps <= last:
                continue  # duplicate records across file boundaries
            last = gps
            if not np.any(sft) or not np.any(sps > 0):
                continue
            if (h.firstfrind != 0 or not np.isclose(h.frinit, 0.)
                    or not np.isclose(h.deltanu*h.tbase, 1.)
                    or not np.isclose(2*h.nsamples*h.tsamplu, h.tbase)
                    or h.tsamplu >= 1/320 or min(h.normd,h.normw) <= 0):
                pytest.fail(f"Expected full-band, DC-starting SFDB09 data in {path}")
            yield path, gps, h, sft


def binary_data(paths, source, duration, tfft, psd_method="median"):
    # One 1024 s record gives 512 s of usable central data. The production
    # routine evaluates the whole block, so gate the provider before merger.
    state = np.random.get_state()
    np.random.seed(102)
    times, cols = [], []
    try:
        for path, gps, h, sft in live_records(paths):
            if not times:
                start, first, native = gps, path.name, h.tbase
            offset = gps-start
            if offset >= duration:
                break
            def gated(t, i, ctx):
                if offset+t[0] >= duration:
                    return np.zeros_like(t), np.zeros_like(t)
                return source(t+offset, i)
            # The provider above already includes the true GPS offset.
            # Replace the live master FFT once, then reconstruct and split.
            # The long PSD uses independent, disjoint regions of this noise.
            master, _ = FFTing.sub_whitenoise(len(sft),h.normd,h.normw,AMP_NOISE)
            master[0] = master[0].real
            ts, fr, _, _, power = FFTing.change_fft_length_longpsd(
                master, h, tfft, 64., 160., inj_provider=providers.Injection(gated, source.ctx),
                num_orig_FFT=0, band=True, white_noise=False, mode=psd_method)
            ts = np.asarray(ts) + h.gps_nsec * 1.e-9
            keep = (ts < start+duration) & (ts > (times[-1] if times else -np.inf))
            times.extend(ts[keep])
            cols.append(power[:,keep])
            if ts[-1]+tfft/2 >= start+duration:
                break
    finally:
        np.random.set_state(state)
    if not times or times[-1]-times[0]+tfft/2 < duration-1.e-5:
        pytest.fail("Insufficient live SFDB coverage for the 314 s binary search")
    return (np.asarray(times),fr,np.concatenate(cols,axis=1)), first, native


def native_cw(paths, antenna, request, mode):
    # Keep original Fourier spacing. Only synthesize the 4 Hz band we search.
    # This is the band-limited injection branch of run_cw_injection.
    f0, h0 = 140.003, 6.4e-24
    times, cols, velocities = [], [], []
    state = np.random.get_state()
    np.random.seed(103)
    try:
        for path, gps, h, sft in live_records(paths):
            if not times:
                start, first, tfft = gps, path.name, h.tbase
                fdot = -6./(128*tfft**2)
                provider = providers.provider_cw(f0,fdot,0.,0.,h0)
                df = 1./tfft
                lo, hi = round(138*tfft), round(142*tfft)
                fr = np.arange(lo,hi)*df
            if h.tbase != tfft:
                pytest.fail("Mixed native TFFT values in CW input")
            elapsed = gps-start
            if elapsed >= 128*tfft:
                break
            if not np.any(sft[lo:hi]):
                continue
            v = np.array([h.vx_eq,h.vy_eq,h.vz_eq])
            if mode == "synthetic":
                v = np.array([9.5e-5+1.4e-6*np.cos(2*np.pi*elapsed/86164.09053),0.,0.])
            elif not 0 < np.linalg.norm(v) < .001:
                pytest.fail("Expected SFDB detector velocity in units of c")
            velocities.append(v)
            ctx = providers.InjContext(SOURCE,*antenna,np.asarray([v]))
            noise,sps = FFTing.sub_whitenoise(len(fr),h.normd,h.normw,AMP_NOISE)
            sps = FFTing.running_median_asd(noise,h.normd,h.normw)
            ds,norm = FFTing.calc_dsfact(h.tsamplu,lo*df,hi*df)
            dt,ns = FFTing.get_downsampled_times_samps(h.tsamplu,h.nsamples,ds,noise)
            assert ns == len(fr) and np.isclose(dt*ns,tfft)
            t = np.arange(ns)*dt
            a,f = provider(t+elapsed,0,ctx)
            st = time_conversions.gmst(time_conversions.gps2mjd(gps))
            ix = np.floor((st+t*24/86164.09053)*9999/24+.5).astype(int)%9999
            response = SOURCE.Hp()*ctx.sid1[ix]+SOURCE.Hc()*ctx.sid2[ix]
            phase = inject.phase_from_frequency(t,f-fr[0])
            injected = inject.inject_sig_into_sft(a*response*np.exp(1j*phase),noise,norm)
            cols.append(abs(injected/(sps/(h.normd*h.normw*np.sqrt(2))))**2)
            times.append(gps)
            if len(times) == 256:
                break
    finally:
        np.random.set_state(state)
    if len(times) < 32:
        pytest.fail(f"Only {len(times)} live CW FFTs. Select a longer H1 stretch.")
    duration = times[-1]-times[0]+tfft/2
    data = np.asarray(times),fr,np.column_stack(cols)
    fh_recovery(request,data,duration,tfft,f0,fdot,h0,np.asarray(velocities),
                "CW Doppler FH",f"{mode} | {first} | {len(times)} live FFTs | white noise")


def selected_fh(counts, cr, info, truth_f, truth_fdot):
    """Select FH candidate locations, then assess recovery using standard CR."""
    f, sd = info["gridx"], info["gridk"]
    mask = (f>=info["minf"]) & (f<=info["maxf"])
    total = int(mask.sum()*len(sd))
    quota = max(1,int(.01*total))
    c, meta, check = cand_sel.hfdf_peak(counts,f,sd,quota,
                                       minf=info["minf"],maxf=info["maxf"])
    info["candidate_report"] = (f"GRID {mask.sum()} x {len(sd)} = {total} pixels | "
        f"primary quota={quota} | selected={c.shape[1]} ({100*c.shape[1]/total:.3f}%)")
    assert c.shape[1], "No selected FH candidates"
    # Keep the existing candidate geometry; use standard CR for recovery.
    # Rows 15/16 retain follow-up diagnostics only.
    candidates = np.zeros((17,c.shape[1]))
    candidates[:6] = c[:6]
    candidates[6] = 0
    candidates[7] = abs(sd[1]-sd[0])
    candidates[8] = info["epoch"]
    candidates[9] = info["dur"]
    candidates[10] = candidates[12] = info["df"]
    candidates[13] = c[0]
    candidates[14] = c[3]
    candidates[15] = meta["robmed"][check["candidate_block"]]
    candidates[16] = meta["robstd"][check["candidate_block"]]
    ix = np.searchsorted(f, c[0])
    ik = np.searchsorted(sd, c[3])
    candidates[5] = cr[ik, ix]
    significant = np.isfinite(candidates[5]) & (candidates[5] > CR_MIN)
    if np.any(significant):
        found,best,dist,_,_ = cand_sel.coin_inj_cand(
            candidates[:,significant],truth_f,truth_fdot,coin_dist=DIST_MAX)
    else:
        # Diagnostic: show the closest candidate even when it fails the cut.
        _,best,dist,_,_ = cand_sel.coin_inj_cand(
            candidates,truth_f,truth_fdot,coin_dist=DIST_MAX)
        found = False
    ix,ik = np.argmin(abs(f-best[0])),np.argmin(abs(sd-best[3]))
    info["analytic_cr"] = cr[ik,ix]
    nearest_index = np.argmin(np.hypot((c[0]-truth_f)/info["df"],
                                        (c[3]-truth_fdot)/candidates[7]))
    near = c[:,nearest_index]
    if not found:
        # A selected signal-like pixel might fail the standard CR cut.
        nearest_dist = np.hypot((near[0]-truth_f)/info["df"],
                                (near[3]-truth_fdot)/candidates[7,nearest_index])
        i0,j0 = np.argmin(abs(f-near[0])),np.argmin(abs(sd-near[3]))
        info["candidate_report"] += (
            f" | nearest selected: {nearest_dist:.2f} bins, follow-up CR={near[5]:.2f}, "
            f"analytical CR={cr[j0,i0]:.2f}")
    return found,best,dist


def fh_recovery(request,data,duration,tfft,f0,fdot,h0,vs,title,description):
    background = {}
    cr,counts,fs,grid,interior = fh_search(data,duration,vs,tfft,diagnostics=background)
    expected = f0+fdot*duration/2
    job = dict(n=0, gridx=fs, gridk=grid, dx=1/tfft, df=1/tfft,
               minf=fs[interior].min(), maxf=fs[interior].max(),
               dur=duration, epoch=data[0][0]+duration/2)
    found,best,dist = selected_fh(counts,cr,job,expected,fdot)
    note(request,title,description,
         f"INJECT  h0={h0:.2e}, TFFT={tfft:g} s, f_ref={expected:.7f} Hz, fdot={fdot:.5e} Hz/s",
         f"{'RECOVER' if found else 'MISS   '} f_ref={best[13]:.7f} Hz, fdot={best[3]:.5e} Hz/s",
         f"CR={best[5]:.2f} (standard) | distance={dist:.2f} bins",
         f"Count={best[4]:g} | noise mu={background['mu']:.6g}, sigma={background['sigma']:.6g}",
         job["candidate_report"])
    assert found and dist <= DIST_MAX
    np.testing.assert_allclose(best[5], (best[4]-background["mu"])/background["sigma"])
    best[15], best[16] = background["mu"], background["sigma"]
    return best


@pytest.mark.parametrize("pn",[False,True],ids=["Newtonian","3.5PN"])
def test_binary_gfh(pn,tmp_path,antenna,request):
    paths = search_files()
    mode = "local" if paths else "synthetic"
    if not paths:
        path,_ = write_sfdb(tmp_path/"binary.SFDB09",GPS,1024.,314.,None,42)
        paths = [path]
    binary_search(paths,mode,pn,antenna,request)


def binary_search(paths,mode,pn,antenna,request,psd_method="median"):
    mc,n,f0,h0=.09,11/3,71.,4.8e-23
    k=float(physics.calc_k(mc))
    duration,tfft=314.,.5
    # Chirp-mass interval 0.075--0.105 Msun, fine enough at the band top.
    lo,hi=map(float,physics.calc_k(np.array([.075,.105])))
    # The runner's native nonuniform k grid, not an over-resolved
    # fixed k step. The two input fdot values encode k bounds at the
    # respective high/low frequency endpoints.
    gridk,_=gfh.andrew_long_transient_grid_k(
        tfft,(64.,160.),(lo*160.**n,hi*64.**n),duration,n)
    gridk=np.asarray(gridk).ravel()
    expected_f = None
    if pn:
        # Equal masses. Solve for the PN epoch giving the same starting frequency.
        m = mc*2**.2
        tau = float(physics.calc_time_to_coalescence(mc,f0))
        def freq(t):
            return float(sim.cbc_calc_pn_freq(m,m,t,3.5)[0])
        tc = optimize.brentq(lambda t: freq(t)-f0, .9*tau, 1.1*tau)
        assert tc > duration+tfft
        expected_f = freq(tc-duration/2)
        p = bound(providers.provider_cbc(m,m,tc,h0),antenna)
    else:
        p = bound(providers.provider_power_law(f0,n,h0,mc=mc),antenna)
    data,first,native = binary_data(paths,p,duration,tfft,psd_method)
    note(request,"PBH SFDB",f"{mode} | {first} | {native:g} s -> {tfft:g} s | "
         f"{len(data[0])} short FFTs | Gaussian master, 4 s {psd_method} long PSD")
    return gfh_recovery(request,data,tfft,duration,n,k,f0,gridk,h0,
                 "3.5PN -> Newtonian GFH" if pn else "Newtonian GFH",mc,expected_f)


@pytest.mark.parametrize("kind",["mono","fdot","doppler"])
def test_cw_fh(kind,antenna,request):
    if kind=="doppler":
        paths = search_files()
        return native_cw(paths or [request.getfixturevalue("sfdbs")[1]],antenna,request,
                         "local" if paths else "synthetic")
    cw=request.getfixturevalue("sfdbs")[1]
    cw_search(kind,cw,antenna,request)


def cw_search(kind,cw,antenna,request):
    f0,h0=140.003,6.4e-24
    fdot=0. if kind=="mono" else -1.2e-5
    vs=None
    if kind=="mono":
        p=providers.provider_sinusoid(f0,h0)
    else:
        p=providers.provider_sinusoid_drift(f0,fdot,h0)
    data=cw_spectrogram(cw,bound(p,antenna,vs))
    return fh_recovery(request,data,CW_DUR,CW_TFFT,f0,fdot,h0,vs,f"CW {kind} FH",
                f"f_start={f0:.6f} Hz | duration={CW_DUR:g} s")


def test_heterodyne_fh(tmp_path,antenna,request):
    # Inject into noisy 8 s blocks. Compare short raw FFTs with long,
    # phase-corrected FFTs of the same samples, without stitching phases.
    f0,fdot,h0 = 140.003,-.002,6.4e-24
    source = bound(providers.provider_sinusoid_drift(f0,fdot,h0),antenna)
    long_tfft = 8.
    path,_ = write_sfdb(tmp_path/"het.SFDB09",GPS,long_tfft,CW_DUR,None,45)
    ts,cols,raw = [],[],[]
    for i,(h,_,sft) in enumerate(records(path)):
        dt = 2*h.tsamplu
        t = np.arange(len(sft))*dt + h.gps_sec-GPS
        amp,f = source(t,i)
        st = time_conversions.gmst(time_conversions.gps2mjd(h.gps_sec))
        ix = np.floor((st+(t-t[0])*24/86164.09053)*9999/24+.5).astype(int)%9999
        response = SOURCE.Hp()*antenna[0][ix]+SOURCE.Hc()*antenna[1][ix]
        injected = inject.inject_into_sft(t,f,amp*response,sft,1.)
        short = np.fft.fft(np.fft.ifft(injected).reshape(2,-1),axis=1)
        short_noise = np.fft.fft(np.fft.ifft(sft).reshape(2,-1),axis=1)
        raw.append(np.array([abs(z)**2/FFTing.running_median_asd(q)**2
                             for z,q in zip(short,short_noise)]))
        corrected = FFTing.heterodyne_from_sft(
            injected,source,dt,time_conversions.gps2mjd(h.gps_sec),
            len(sft),GPS,h.gps_sec)
        corrected_noise = FFTing.heterodyne_from_sft(
            sft,source,dt,time_conversions.gps2mjd(h.gps_sec),
            len(sft),GPS,h.gps_sec)
        fr = np.arange(len(sft))/long_tfft
        band = (fr>=137.) & (fr<=143.)
        power = abs(corrected[band])**2
        cols.append(power/FFTing.running_median_asd(corrected_noise)[band]**2)
        ts.append(h.gps_sec)
    # Non-overlapping 4 s spectra from the same data. Use the full run
    # for the pre-correction FH search instead of two raw maxima.
    raw_power = np.concatenate(raw[::2],axis=0).T
    raw_freq = np.arange(len(raw_power))/4
    raw_band = (raw_freq >= 110.) & (raw_freq <= 165.)
    raw_power = raw_power[raw_band]
    raw_times = ts[0]+2.+4.*np.arange(raw_power.shape[1])
    slopes = np.arange(-100,1)/(4*CW_DUR)
    raw_data = raw_times,raw_freq[raw_band],raw_power
    cr,counts,fs,grid,interior = fh_search(raw_data,CW_DUR,tfft=4.,grid=slopes)
    job = dict(n=0,gridx=fs,gridk=grid,dx=.25,df=.25,dur=CW_DUR,
               epoch=raw_times[0]+CW_DUR/2,minf=fs[interior].min(),maxf=fs[interior].max())
    ok,pre,d = selected_fh(counts,cr,job,f0+fdot*(CW_DUR/2+2.),fdot)
    note(request,"Before heterodyning",
         f"INJECT  h0={h0:.2e}, fdot={fdot:.5e} Hz/s | TFFT=4 s",
         f"{'RECOVER' if ok else 'MISS'}: selected fdot={pre[3]:.5e} Hz/s | CR={pre[5]:.2f} | distance={d:.2f} bins",
         f"Analytical CR={job['analytic_cr']:.2f}",
         f"Count={pre[4]:g} | robust median={pre[15]:.6g}, sigma={pre[16]:.6g}",
         job["candidate_report"])
    data = np.asarray(ts),fr[band],np.column_stack(cols)
    best = fh_recovery(request,data,CW_DUR,long_tfft,f0,0.,h0,None,"Heterodyne FH",
                       f"Raw fdot={fdot:g} Hz/s | 4 s -> 8 s | expected residual fdot=0")
    # The raw weak-signal search is a diagnostic; only corrected recovery gates the test.
    assert abs(best[3]) <= 1/(long_tfft*CW_DUR)


# Fixed-seed median references are explicitly recorded to a separate file.
# Normal tests never update the baseline or accept missing reference values.
REFERENCE_FILE = Path(__file__).with_name("median_references.json")


def check_median_reference(key, actual, fields, request):
    actual = dict(zip(fields, map(float, actual)))
    assert all(np.isfinite(list(actual.values())))
    output = os.environ.get("PYHOUGH_RECORD_MEDIAN")
    if output:
        path = Path(output)
        assert path.resolve() != REFERENCE_FILE.resolve(), "Record to a review file first"
        records = json.loads(path.read_text()) if path.exists() else {}
        records[key] = actual
        path.write_text(json.dumps(records, indent=2, sort_keys=True)+"\n")
        note(request, "Median reference proposal " + key, str(actual))
        pytest.skip("Reference recorded for review; not a regression pass")
    assert REFERENCE_FILE.exists(), "Missing reviewed median_references.json; see pipeline README"
    expected = json.loads(REFERENCE_FILE.read_text())[key]
    assert set(actual) == set(expected)
    for field in fields:
        if field == "count":
            assert actual[field] == expected[field]
        else:
            np.testing.assert_allclose(actual[field], expected[field], rtol=1e-8, atol=0.,
                                       err_msg=f"{key}: {field}")


@pytest.fixture(scope="module")
def regression_sfdbs(tmp_path_factory):
    root = tmp_path_factory.mktemp("reference_sfdb")
    short,_ = write_sfdb(root/"ns.SFDB09",1368979913,8.,2000.,None,42,psd_method="median")
    binary,_ = write_sfdb(root/"pbh.SFDB09",1370000000,1024.,314.,None,42,psd_method="median")
    return short,binary


@pytest.mark.parametrize("model", ["n1","n3","n5","n7","0PN","3.5PN"])
def test_gfh_numerical_regression(model,regression_sfdbs,antenna,request):
    short,binary = regression_sfdbs
    if model.startswith("n"):
        actual = neutron_star_search(float(model[1:]),short,antenna,request,psd_method="median")
    else:
        actual = binary_search([binary],"fixed synthetic",model=="3.5PN",antenna,request,psd_method="median")
    check_median_reference(model, actual, ("frequency","k","count","mu","sigma","CR","distance"), request)


@pytest.fixture(scope="module")
def fixed_cw_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("reference_cw")
    return write_sfdb(root/"cw.SFDB09",1370000000,64.,8192.,None,43,psd_method="median")[0]


@pytest.mark.parametrize("kind", ["mono","fdot"])
def test_fh_numerical_regression(kind,fixed_cw_file,antenna,request):
    best = cw_search(kind,fixed_cw_file,antenna,request)
    check_median_reference(kind, best[[0,3,4,5,15,16]],
                           ("frequency","fdot","count","CR","mu","sigma"), request)

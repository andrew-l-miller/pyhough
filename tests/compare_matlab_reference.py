"""Strict BinaryGFH-v2 MATLAB/PyHough regression using external MAT fixtures.

Run from the repository root. No detector files are downloaded or modified.
The reference files must be from the same corrected PBH job.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat
from pyhough import FFTing, cand_sel, gfh, physics, pm, time_conversions
from pyhough.pbh_injections import MatlabPBHInjection
from pyhough.pbh_coincidences import pbh_coincidences, candidate_matrix
from pyhough import pbh_followup as fu


class Checks:
    """Report comparisons without hiding failures in later stages."""
    def __init__(self):
        self.failures = []

    def check(self, name, actual, expected, *, exact=False, rtol=1e-8, atol=0.):
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            print(f"FAIL {name}: shapes {a.shape} vs {b.shape}")
            self.failures.append(name)
            return False
        match = (a == b) if exact else np.isclose(a, b, rtol=rtol, atol=atol)
        ok = bool(np.all(match))
        diff = np.max(np.not_equal(a,b), initial=0) if a.dtype==bool or b.dtype==bool else np.max(np.abs(a-b), initial=0)
        print(f"{'PASS' if ok else 'FAIL'} {name:39s} "
              f"{np.count_nonzero(match)}/{a.size} agree; max abs={diff:.9g}")
        if not ok:
            self.failures.append(name)
        return ok


def check_injection_snapshot(checks, fixture, signal, noise, asd, normd, normw):
    """Compare intermediate waveform stages without borrowing MATLAB signals."""
    for key in ("tt", "simamps", "fsss", "inject_fs", "Hp", "Hc", "sid1", "sid2",
                "i1", "signal_t_ref", "sim", "dtori", "NORM"):
        checks.check("injection "+key, signal[key], fixture[key],
                     exact=key=="i1", atol=1e-10 if key!="i1" else 0.)
    checks.check("injection pre-SFT", noise/np.sqrt(2), fixture["sft_before"], atol=1e-9)
    injected = noise + np.sqrt(2)*signal["sim"]
    checks.check("injection post-SFT", injected/np.sqrt(2), fixture["sft_after"], atol=1e-9)
    checks.check("injection physical ASD", asd*normd*normw, fixture["sps"])
    # Compare the physically equivalent equalized power directly.
    expected = abs(fixture["sft_after"])**2/(fixture["sps"]/(normd*normw*np.sqrt(2)))**2
    checks.check("injected equalized power", abs(injected)**2/asd**2, expected, atol=1e-8)


def verify_sfdb(paths, peak, checks, threshold, require_full, injection_paths=()):
    """Compare independently rebuilt spectra/peaks to each overlapping SFT.

    Returns a rebuilt peakmap only when all reference timestamps are covered.
    Science flags are reference inputs, not an independently verified veto.
    """
    basic = peak["basic_info"]
    tfft = float(peak["TFFT"])
    minf, maxf = float(peak["minf"]), float(peak["maxf"])
    mat_times = np.asarray(basic["tim"])
    index = np.asarray(basic["index"], dtype=int) - 1
    pout = peak["pout"]
    science = np.asarray(basic["is_science"]).astype(bool)
    generated = {}
    injections = {}
    for path in injection_paths:
        fixture = loadmat(path, simplify_cells=True)
        gps = float(fixture["piahead"]["gps_sec"])
        if gps in injections:
            raise ValueError("Duplicate injection snapshot GPS")
        for field in ("f0", "h0", "n", "kn", "a", "d", "psi", "cosiota", "t00"):
            if fixture["sour"][field] != peak["sour"][field]:
                raise ValueError("Injection fixture source differs from peakmap: "+field)
        injections[gps] = fixture
    seen_injections = set()

    for path in paths:
        ref = loadmat(path, simplify_cells=True)
        print(f"\nSFDB reference: {path}")
        if ref["TFFT"] != tfft or not np.array_equal(ref["freq_band"], [minf, maxf]):
            raise ValueError("SFDB fixture has a different FFT duration or band")
        if ref["icwhite"]:
            raise ValueError("This regression requires real/noise-only SFDBs, not white replacement")
        header = SimpleNamespace(**ref["master_piahead"])
        dt = header.tsamplu
        normd = np.sqrt(dt / (tfft / dt))
        normw = header.normw
        # Internal Python FFT and ASD are sqrt(2) times the MATLAB FFT and
        # MATLAB unnormalized ASD. Multiplying by normd*normw gives physical ASD.
        t, freqs, z, asd, power = FFTing.change_FFT_length(
            ref["master_sft"], header, tfft, minf, maxf, psd_method="ar"
        )
        t = np.asarray(t)
        start, stop, *_ = FFTing.get_sft_sps_and_f_inds(
            minf, maxf, len(freqs), 1/tfft, 1, 1)
        band = slice(start, stop)
        band_freqs = freqs[band]
        checks.check("FFT band frequencies", band_freqs, basic["freqs"], exact=True)

        # Test estimator separately on MATLAB's exact short FFT input and
        # compare independently reconstructed full-length FFTs and ASDs.
        short_fft, short_asd, short_time = [], [], []
        for fft_ref, asd_ref, h in zip(ref["ref_sft"], ref["ref_sps"], ref["ref_headers"]):
            i = int(np.argmin(abs(t-h["gps_sec"])))
            short_time.append(t[i])
            short_fft.append(z[:, i]/np.sqrt(2))
            short_asd.append(asd[:, i]*normd*normw)
        checks.check("short SFT GPS timestamps", short_time,
                     [h["gps_sec"] for h in ref["ref_headers"]], exact=True)
        checks.check("reconstructed short FFTs", short_fft,
                     list(ref["ref_sft"]), atol=1e-9)
        checks.check("reconstructed ASD (physical)", short_asd, list(ref["ref_sps"]))
        direct = [FFTing.USE_reestimate_pow_spec(fft_ref, 1/tfft, h["normd"], h["normw"])
                  for fft_ref, h in zip(ref["ref_sft"], ref["ref_headers"])]
        checks.check("AR applied to MATLAB FFTs", direct, list(ref["ref_sps"]))
        raw_ratio = [abs(fft_ref)**2/(asd_ref/(h["normd"]*h["normw"]*np.sqrt(2)))**2
                     for fft_ref, asd_ref, h in zip(ref["ref_sft"], ref["ref_sps"], ref["ref_headers"])]
        irefs = [int(np.argmin(abs(t-h["gps_sec"]))) for h in ref["ref_headers"]]
        checks.check("equalized power (all short bins)", power[:, irefs].T, raw_ratio, atol=1e-9)

        if injections:
            injector = MatlabPBHInjection(
                peak["sour"], peak["t00"], band_freqs, (minf,maxf), dt, peak["det"])
            for i, gps in enumerate(t):
                shifted_mjd = float(time_conversions.gps2mjd(gps))+tfft/86400.
                j = int(np.argmin(abs(mat_times-shifted_mjd)))
                if abs(mat_times[j]-shifted_mjd)*86400 > 2e-6 or j in generated:
                    continue
                if not np.any(z[:,i]):
                    continue
                signal = injector.samples(gps)
                noise = z[band,i].copy()
                if gps in injections:
                    check_injection_snapshot(checks,injections[gps],signal,noise,
                                             asd[band,i],normd,normw)
                    seen_injections.add(gps)
                # ASD remains the noise-only estimate, as in method A.
                # Check the legacy MATLAB normalized increment, while keeping
                # the real-noise Python FFT in its own sqrt(2) convention.
                z[band,i] = injector.add_to_sft(noise,gps,samples=signal)
                noise_asd = asd[band,i]
                power[band,i] = np.divide(abs(z[band,i])**2,noise_asd**2,
                    out=np.zeros_like(noise_asd),where=noise_asd>0)

        # Use the actual package peakmap routine, not a duplicate implementation.
        pt, pf, pp, ix = pm.make_peakmap_from_spectrogram(
            t, band_freqs, power[band], threshold, include_edges=True)
        physical_asd = asd[band]*normd*normw
        n_before = len(generated)
        for i, gps in enumerate(t):
            mjd = float(time_conversions.gps2mjd(gps))
            # MATLAB peak timestamps are starts; basic_info.tim is shifted
            # by one TFFT. Match times at microsecond precision.
            shifted_mjd = mjd + tfft/86400.
            j = int(np.argmin(abs(mat_times-shifted_mjd)))
            if abs(mat_times[j]-shifted_mjd)*86400 > 2e-6 or j in generated:
                continue
            a, b = ix[i:i+2]
            bins = np.searchsorted(band_freqs, pf[a:b])
            values = np.vstack((time_conversions.gps2mjd(pt[a:b]), pf[a:b], pp[a:b],
                                np.full(b-a, float(science[j])), physical_asd[bins, i]))
            generated[j] = (values, physical_asd[:, i], shifted_mjd)
        print(f"Matched {len(generated)-n_before} additional SFT timestamps")

    if injections:
        checks.check("injection snapshot coverage",len(seen_injections),len(injections),exact=True)
    rows = sorted(generated)
    if not rows:
        raise ValueError("No SFDB timestamps overlap the MATLAB peakmap")
    actual = np.hstack([generated[j][0] for j in rows])
    expected = np.hstack([pout[:, index[j]:index[j+1]] for j in rows])
    checks.check("peak counts per SFT", [generated[j][0].shape[1] for j in rows],
                 np.diff(index)[rows], exact=True)
    checks.check("peak frequencies", actual[1], expected[1], exact=True)
    origin = mat_times[0]
    checks.check("peak MJD times (seconds)", (actual[0]-origin)*86400,
                 (expected[0]-origin)*86400, rtol=0, atol=2e-6)
    checks.check("peak equalized power", actual[2], expected[2], atol=1e-9)
    checks.check("peak weights (shared science flags)", actual[3], expected[3], exact=True)
    checks.check("peak physical ASD", actual[4], expected[4])
    checks.check("all band ASD bins", [generated[j][1] for j in rows],
                 basic["allsps"][rows])
    coverage = len(rows) == len(mat_times)
    print(f"SFDB coverage: {len(rows)}/{len(mat_times)} SFTs; "
          f"{actual.shape[1]}/{pout.shape[1]} peaks.")
    if not coverage:
        print("PARTIAL: remaining SFTs require additional master SFDB fixtures.")
        if require_full:
            checks.failures.append("full SFDB coverage")
        return None
    new_basic = dict(basic, tim=np.array([generated[j][2] for j in rows]),
                     index=np.r_[0, np.cumsum([generated[j][0].shape[1] for j in rows])]+1)
    return actual, new_basic


def verify_hough(peak, ref, checks, minimum, regenerated=None):
    job = ref["hm_job"]
    basic = peak["basic_info"]
    n = job["n"]
    for field in ("minf", "maxf", "dur", "TFFT", "Mcmin", "Mcmax", "t00", "det", "run"):
        if peak[field] != ref[field]:
            raise ValueError(f"Mismatched reference files: {field}")
    if not np.isclose(n, 11/3):
        raise ValueError("This comparison is for PBH inspiral searches")
    pout = peak["pout"]
    if regenerated is not None:
        pout, basic = regenerated
        print("\nGFH input: independently rebuilt SFDB peakmap")
    else:
        print("\nGFH input: saved MATLAB peakmap (downstream-only comparison)")

    p0 = pm.calc_p0_empirical(pout[3], basic["index"].astype(int)-1, len(basic["freqs"]))
    checks.check("p0", p0, peak["p0_emp"], exact=True)
    fdot = [physics.calc_fdot_chirp(peak["Mcmin"], peak["minf"]),
            physics.calc_fdot_chirp(peak["Mcmax"], peak["maxf"])]
    k, _ = gfh.andrew_long_transient_grid_k(
        peak["TFFT"], [peak["minf"], peak["maxf"]], fdot, peak["dur"], n)
    k = np.asarray(k).ravel()
    mc = physics.calc_mc_with_k(k)
    k = k[(mc > peak["Mcmin"]) & (mc < peak["Mcmax"])]
    checks.check("k grid", k, job["gridk"])
    epoch = job["epoch"]
    config = {key: job[key] for key in
              ("minf", "maxf", "df", "dur", "n", "ref_perc_time", "frenh")}
    config.update(gridk=k, epoch=epoch)
    counts, info = gfh.LongT_GENERALIZED_fasthough_nonuni(pout, config)
    checks.check("x grid", info["gridx"], job["gridx"])
    checks.check("delta x", info["dx"], job["dx"])
    checks.check("Hough number counts", counts.T, ref["hfdf"]["y"], exact=True)
    mu, st = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
        info["gridx"], k, n, peak["TFFT"], basic, epoch, p0)
    mu_ok = checks.check("MU", mu, job["MU"], atol=1e-10)
    st_ok = checks.check("ST", st, job["ST"], atol=1e-10)
    if not (mu_ok and st_ok):
        # Diagnostic only: never turn a strict failure into a pass.
        nominal = dict(basic)
        nominal.pop("freqs", None)
        u0, s0 = gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids(
            info["gridx"], k, n, peak["TFFT"], nominal, epoch, p0)
        if np.allclose(u0, job["MU"], rtol=1e-8, atol=1e-10) and np.allclose(s0, job["ST"], rtol=1e-8, atol=1e-10):
            print("DIAGNOSTIC: MATLAB background matches nominal rather than actual FFT frequencies.")
    cr = np.divide(counts.T-mu, st, out=np.zeros_like(mu), where=st>0)
    checks.check("CR", cr, ref["CR"], atol=1e-10)
    ref_cand = np.asarray(ref["cand2"]).reshape(17, -1).copy()
    ref_cand = ref_cand[:, np.any(ref_cand != 0, axis=0)]
    ref_cand[3] = abs(ref_cand[3])  # physical positive inspiral convention
    quota = max(minimum, int(np.floor(counts.size*ref["fap"])))
    isolated, diag = cand_sel.select_cands_transients_nonuni(ref["CR"], dict(job), quota)
    isolated = isolated[:, np.any(isolated != 0, axis=0)]
    checks.check("candidates (shared CR)", isolated, ref_cand)
    for key in ("robst", "robmed", "robstd"):
        checks.check("selector "+key, diag[key], ref["job_info"][key], atol=1e-10)
    info.update(MU=mu, ST=st)
    cand, _ = cand_sel.select_cands_transients_nonuni(cr, info, quota)
    cand = cand[:, np.any(cand != 0, axis=0)]
    checks.check("candidate pixels (x,k)", cand[[0,3]], ref_cand[[0,3]])
    checks.check("candidate records (all rows)", cand, ref_cand)


def verify_coincidence(path, checks):
    """Compare detector candidates passed to MATLAB's actual coincidence code."""
    ref = loadmat(path, simplify_cells=True)
    actual = pbh_coincidences(ref["Lcand"], ref["Hcand"], ref["distance"], ref["job_info"])
    expected = ref["coin"]
    print(f"\nCoincidence reference: {path}")
    checks.check("coincidence pair count", len(actual["d"]),
                 np.asarray(expected["d"]).size, exact=True)
    for key in ("cand1", "cand2"):
        checks.check("coincidence "+key, actual[key], candidate_matrix(expected[key]),
                     rtol=1e-9, atol=0)
    checks.check("coincidence distances", actual["d"], np.asarray(expected["d"]).ravel(),
                 rtol=1e-9, atol=1e-10)
    checks.check("coincidence epoch convention", actual["kepoch"], expected["kepoch"], exact=True)


def verify_followup(path, checks):
    """Rebuild the retained SFTs from masters, then run the entire residual FH
    and pair-veto calculation. SFT selection and science flags are shared."""
    ref = loadmat(path, simplify_cells=True)
    print(f"\nFollow-up reference: {path}")
    injection_source = ref.get("true_source")
    maps, sources = [], []
    initial_sources = [fu.source_from_candidate(ref["coarse_"+det],ref["tstart"],
                                                ref["band"],det) for det in ("L","H")]
    injection_trials = (None if injection_source is None else
        fu.injection_uncertainty_trials(*initial_sources,bool(ref["uncert_flag"]),
                                       cr_threshold=ref["CR_thr"]))
    for i,det in enumerate(("L", "H")):
        r = ref[det+"ref"]
        initial = initial_sources[i]
        for key in ("x0","kn","f0","df0","pepoch","fepoch","ux","uk","dur","tfft"):
            checks.check(det+" coarse source "+key,initial[key],ref[det+"0"][key])
        trials = (fu.uncertainty_trials(initial, bool(ref["uncert_flag"]))
                  if injection_trials is None else injection_trials[i])
        checks.check(det+" uncertainty trial count",len(trials),ref["N_fus"],exact=True)
        source = trials[int(ref["fu"])-1]
        sources.append(source)
        for key in ("x0","kn","f0","df0"):
            checks.check(det+" source "+key,source[key],ref[det+"sour"][key])
        cfg = fu.followup_config(source,ref["factor"],injection_source=injection_source)
        checks.check(det+" FU epoch seconds",(cfg["epoch"]-r["config"]["epoch"])*86400,0.,rtol=0,atol=2e-6)
        for key in ("minf","maxf","dur","df","ref_perc_time","sd"):
            checks.check(det+" FU config "+key,cfg[key],r["config"][key])
        fft = r["fft"]
        headers = fft["headers"]
        masters = fft["masters"]
        if isinstance(headers,dict):
            headers,masters = [headers],[masters]
        checks.check(det+" heterodyne sample dt",np.full(np.size(fft["gps"]),1/(cfg["maxf"]-cfg["minf"])),fft["sample_dt"])
        rebuilt = fu.rebuild_peakmap(zip(headers,masters),source,cfg,fft["gps"],
                            np.where(np.asarray(r["science"]),1.,1e-20),
                            injection_source=injection_source)
        fft_keys = ("pre","post","asd") if injection_source is None else ("pre","injected","post","asd")
        for key in fft_keys:
            checks.check(det+" FU FFT "+key,rebuilt[key],fft[key],atol=1e-9 if key!="asd" else 0)
        checks.check(det+" FU frequency bins",rebuilt["basic"]["freqs"],r["basic"]["freqs"],exact=True)
        checks.check(det+" FU peak indices",rebuilt["basic"]["index"],r["basic"]["index"],exact=True)
        checks.check(det+" FU SFT times seconds",(rebuilt["basic"]["tim"]-cfg["epoch"])*86400,(np.asarray(r["basic"]["tim"])-cfg["epoch"])*86400,rtol=0,atol=2e-6)
        for row,key in enumerate(("time","frequency","power","weight","ASD")):
            a,b = rebuilt["peaks"][row],np.asarray(r["peaks"])[row]
            if row==0:
                a,b = (a-cfg["epoch"])*86400,(b-cfg["epoch"])*86400
            checks.check(det+" FU peaks "+key,a,b,rtol=0 if row==0 else 1e-8,
                         atol=2e-6 if row==0 else 1e-9 if row==2 else 0)
        # Separate the actual Hough algorithm comparison from any upstream
        # peak mismatch, then repeat it with the independently rebuilt map.
        for label,p,basic in (("shared",r["peaks"],r["basic"]),
                              ("rebuilt",rebuilt["peaks"],rebuilt["basic"])):
            result = fu.followup_map(p,basic,source,cfg)
            for key in ("freqs","sds","HM","P0","MU","ST","NVALID","CR","cand2"):
                av,bv=np.asarray(result[key]),np.asarray(r[key])
                if key=="cand2":
                    av,bv=av.reshape(11,-1),bv.reshape(11,-1)
                    checks.check(det+" "+label+" candidate epochs seconds",(av[8]-cfg["epoch"])*86400,(bv[8]-cfg["epoch"])*86400,rtol=0,atol=2e-6)
                if key in ("MU","ST","CR"):
                    checks.check(det+" "+label+" "+key+" finite mask",np.isfinite(av),np.isfinite(bv),exact=True)
                    if av.shape==bv.shape:
                        av,bv=av[np.isfinite(bv)],bv[np.isfinite(bv)]
                checks.check(det+" "+label+" "+key,av,bv,
                             exact=key in ("HM","NVALID"),atol=1e-10 if key=="CR" else 0)
        maps.append(result)
    if injection_source is None:
        result = fu.evaluate_trial(*maps,*sources,int(ref["N_fus"]),factor=ref["factor"],
                                   distance=ref["distance"],fap=ref["fap"])
        decision_keys = ("veto","no_coin","threshold","Lcand","Hcand","nc_L_new","nc_H_new")
    else:
        result = fu.evaluate_injection_trial(*maps,*sources,factor=ref["factor"],
                              distance=ref["distance"],cr_threshold=ref["CR_thr"])
        decision_keys = ("veto","no_coin","threshold","Lcand","Hcand")
    for key in decision_keys:
        checks.check("FU "+key,result[key],ref[key],exact=key in ("veto","no_coin"))
    for key in ("cand1","cand2","d"):
        a,b=np.asarray(result["coin"][key]),np.asarray(ref["coin"][key])
        if key!="d":
            a,b=a.reshape(11,-1),b.reshape(11,-1)
        else:
            a,b=a.ravel(),b.ravel()
        checks.check("FU coincidence "+key,a,b,atol=1e-10 if key=="d" else 0)
    return [dict(cand2=m["cand2"]) for m in maps],sources



def verify_followup_grid(path, checks):
    """Read nine trial files, rebuild each independently, verify all 81 pairs."""
    path=Path(path)
    ref=loadmat(path,simplify_cells=True)
    pair=path.stem.rsplit("_",1)[1]
    n=int(ref["N_fus"])
    lm,hm,ls,hs=[],[],[],[]
    for i in range(1,n+1):
        maps,sources=verify_followup(path.parent/f"PBH_FU_inj_pair_{pair}_trial_{i:02d}.mat",checks)
        lm.append(maps[0]); hm.append(maps[1]); ls.append(sources[0]); hs.append(sources[1])
    scores,no_pair=fu.injection_grid_scores(lm,hm,ls,hs)
    finite=np.isfinite(ref["scores"])
    checks.check("grid score finite mask",np.isfinite(scores),finite,exact=True)
    checks.check("grid eligible best mean CR",scores[finite],ref["scores"][finite],atol=1e-10)
    checks.check("grid no coincidence",no_pair,ref["no_pair"],exact=True)
    for j,thr in enumerate(np.asarray(ref["replay_thresholds"]).ravel()):
        print(f"Grid replay CR threshold {thr:.10g}")
        replay=fu.replay_injection_grid(scores,no_pair,thr)
        for key,v in replay.items():
            expected=np.asarray(ref[key])
            expected=expected[j] if expected.ndim==1 else expected[:,j]
            checks.check("grid "+key,v,expected,exact=True)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peakmap", nargs="?")
    parser.add_argument("houghmap", nargs="?")
    parser.add_argument("--sfdb-reference", action="append", default=[],
                        help="MAT file with master and short FFT references; repeat for multiple masters")
    parser.add_argument("--injection-reference", action="append", default=[],
                        help="MATLAB intermediate injection snapshot, repeat for each master")
    parser.add_argument("--threshold", type=float, default=2.5)
    parser.add_argument("--min-candidates", type=int, default=10)
    parser.add_argument("--require-full-sfdb", action="store_true",
                        help="Fail if any reference peakmap SFT has not been independently reconstructed")
    parser.add_argument("--coincidence-reference", action="append", default=[],
                        help="MATLAB candidate-to-coincidence fixture; repeat if needed")
    parser.add_argument("--followup-reference", action="append", default=[],
                        help="MATLAB FU reference with master SFTs; repeat for each trial")
    parser.add_argument("--followup-grid-reference", action="append", default=[],
                        help="MATLAB injection grid summary; loads adjacent trial fixtures")
    args = parser.parse_args(argv)
    if args.peakmap is None or args.houghmap is None:
        if args.peakmap or args.houghmap or not (args.coincidence_reference or args.followup_reference or args.followup_grid_reference) or args.sfdb_reference or args.injection_reference or args.require_full_sfdb:
            parser.error("Supply both peakmap and houghmap, or coincidence/follow-up references only")
        checks = Checks()
        for path in args.coincidence_reference:
            verify_coincidence(path, checks)
        for path in args.followup_reference:
            verify_followup(path, checks)
        for path in args.followup_grid_reference:
            verify_followup_grid(path, checks)
        label = "Strict follow-up comparison:" if args.followup_reference or args.followup_grid_reference else "Strict coincidence comparison:"
        print(label, "FAIL" if checks.failures else "PASS")
        return int(bool(checks.failures))
    if args.threshold <= 0:
        parser.error("peakmap threshold must be positive")
    if args.require_full_sfdb and not args.sfdb_reference:
        parser.error("--require-full-sfdb needs at least one --sfdb-reference")
    peak = loadmat(args.peakmap, simplify_cells=True)
    hm = loadmat(args.houghmap, simplify_cells=True)
    if ("sour" in peak) != bool(args.injection_reference):
        parser.error("Injected peakmaps require --injection-reference; noise-only maps must omit it")
    if args.injection_reference and not args.sfdb_reference:
        parser.error("Injection comparison requires master SFDB reference files")
    checks = Checks()
    rebuilt = verify_sfdb(args.sfdb_reference, peak, checks, args.threshold,
                          args.require_full_sfdb, args.injection_reference) if args.sfdb_reference else None
    verify_hough(peak, hm, checks, args.min_candidates, rebuilt)
    for path in args.coincidence_reference:
        verify_coincidence(path, checks)
    for path in args.followup_reference:
        verify_followup(path, checks)
    print("\nStrict comparison:", "FAIL: "+", ".join(checks.failures) if checks.failures else "PASS")
    print("Scope:", "complete SFDB-to-candidates (reference science flags)" if rebuilt is not None
          else "downstream comparison; SFDB coverage incomplete or not requested")
    return int(bool(checks.failures))


if __name__ == "__main__":
    raise SystemExit(main())

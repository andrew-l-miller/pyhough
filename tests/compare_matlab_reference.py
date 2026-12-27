"""Strict BinaryGFH-v2 MATLAB/PyHough regression using external MAT fixtures.

Run from the repository root. No detector files are downloaded or modified.
The reference files must be from the same corrected, noise-only PBH job.
"""
import argparse
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat
from pyhough import FFTing, cand_sel, gfh, physics, pm, time_conversions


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
        diff = np.max(np.abs(a-b), initial=0)
        print(f"{'PASS' if ok else 'FAIL'} {name:39s} "
              f"{np.count_nonzero(match)}/{a.size} agree; max abs={diff:.9g}")
        if not ok:
            self.failures.append(name)
        return ok


def verify_sfdb(paths, peak, checks, threshold, require_full):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peakmap")
    parser.add_argument("houghmap")
    parser.add_argument("--sfdb-reference", action="append", default=[],
                        help="MAT file with master and short FFT references; repeat for multiple masters")
    parser.add_argument("--threshold", type=float, default=2.5)
    parser.add_argument("--min-candidates", type=int, default=10)
    parser.add_argument("--require-full-sfdb", action="store_true",
                        help="Fail if any reference peakmap SFT has not been independently reconstructed")
    args = parser.parse_args(argv)
    if args.threshold <= 0:
        parser.error("peakmap threshold must be positive")
    if args.require_full_sfdb and not args.sfdb_reference:
        parser.error("--require-full-sfdb needs at least one --sfdb-reference")
    peak = loadmat(args.peakmap, simplify_cells=True)
    hm = loadmat(args.houghmap, simplify_cells=True)
    checks = Checks()
    rebuilt = verify_sfdb(args.sfdb_reference, peak, checks, args.threshold,
                          args.require_full_sfdb) if args.sfdb_reference else None
    verify_hough(peak, hm, checks, args.min_candidates, rebuilt)
    print("\nStrict comparison:", "FAIL: "+", ".join(checks.failures) if checks.failures else "PASS")
    print("Scope:", "complete SFDB-to-candidates (reference science flags)" if rebuilt is not None
          else "downstream comparison; SFDB coverage incomplete or not requested")
    return int(bool(checks.failures))


if __name__ == "__main__":
    raise SystemExit(main())

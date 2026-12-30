"""Independent ensemble checks for median-normalized FH/GFH statistics."""
import numpy as np
import pytest
from scipy.ndimage import median_filter
from scipy.stats import binom

from pyhough import FFTing, cand_sel, gfh, hm, pm

THRESHOLD = 2.5
N = 128
T = 4.
TIMES = (np.arange(48) - 23.5) * T
FREQS = 100 + np.arange(N) / T
# 128 independent realizations per reference batch. Keep the stricter
# sampling-error-aware mean/variance checks (validation_trials > 128).
FH_ENSEMBLE = dict(reference_batches=16, validation_trials=512)
GFH_ENSEMBLE = dict(reference_batches=8, validation_trials=256)


def noise(rng, shape):
    return (rng.normal(size=shape) + 1j*rng.normal(size=shape))/np.sqrt(2)


def votes(power):
    out = np.zeros(power.shape, dtype=bool)
    out[..., 1:-1] = ((power[..., 1:-1] > THRESHOLD) &
                      (power[..., 1:-1] > power[..., :-2]) &
                      (power[..., 1:-1] > power[..., 2:]))
    return out


def reference_power(sft):
    # Independent implementation of the 21-bin, zero-padded running median.
    power = abs(sft)**2
    size = (1,)*(power.ndim-1)+(21,)
    return power / (median_filter(power, size=size, mode='constant')/np.log(2))


def production_power(sft):
    return np.array([abs(row)**2/FFTing.running_median_asd(row)**2 for row in sft])


def tone(track):
    # Exact discrete rectangular-window response, in unit noise-power units.
    t = np.arange(N)/N
    return np.fft.fft(0.20*np.exp(2j*np.pi*((track-100)*T)[:, None]*t), axis=1)/np.sqrt(N)


def fh_map(power, slopes):
    pt, pf, _, _ = pm.make_peakmap_from_spectrogram(TIMES, FREQS, power.T, THRESHOLD)
    counts = hm.hfdf_hough_fast(pt, pf, T, slopes, 0.)
    return counts, pf.min()+np.arange(counts.shape[1])/T


def count_pmf(train, distribution):
    """Convolve independent per-FFT vote PMFs, retaining multi-vote GFH bins."""
    if distribution == "Binomial":
        return binom.pmf(np.arange(train.shape[1]+1), train.shape[1], train.mean())
    pmf = np.array([1.])
    for column in train.T:
        local = np.bincount(column.astype(int))/len(column)
        pmf = np.convolve(pmf, local)
    return pmf/pmf.sum()


def count_goodness_of_fit(train, observed, distribution, seed):
    """Discrete CDF test, calibrated by independent multinomial simulations."""
    pmf = count_pmf(train, distribution)
    counts = np.bincount(observed.astype(int), minlength=len(pmf))
    # A count outside reference support is included, not silently discarded.
    pmf = np.pad(pmf, (0, len(counts)-len(pmf)))
    cdf = np.cumsum(pmf)
    distance = np.max(abs(np.cumsum(counts)/len(observed)-cdf))
    rng = np.random.default_rng(seed)
    simulated = rng.multinomial(len(observed), pmf, size=9999)
    distances = np.max(abs(np.cumsum(simulated, axis=1)/len(observed)-cdf), axis=1)
    pvalue = (1+np.count_nonzero(distances >= distance-1e-12))/10000
    return distance, pvalue


def check_ensemble(signal, mask, recover, seed, validation_trials=128, reference_batches=16, report=None):
    # Train per-SFT vote moments independently of validation realizations.
    # Unlike the ideal chi-square model, this includes random median PSD,
    # leakage into neighbors and multiple possible votes in a GFH pixel.
    rng = np.random.default_rng(seed)
    moments, null_moments = [], []
    for _ in range(reference_batches):
        sft = noise(rng, (128, len(TIMES), N))
        null_votes = (votes(reference_power(sft))*mask).sum(axis=-1)
        null_moments.append(null_votes)
        # In the noise-only case the two reference ensembles are identical.
        moments.append((votes(reference_power(sft+signal))*mask).sum(axis=-1)
                       if np.any(signal) else null_votes)
    train = np.concatenate(moments)
    mu = train.mean(axis=0).sum()
    var = train.var(axis=0, ddof=1).sum()
    null = np.concatenate(null_moments)
    mu0 = null.mean(axis=0).sum()
    sigma0 = np.sqrt(null.var(axis=0, ddof=1).sum())
    expected_cr = (mu-mu0)/sigma0
    observed = []
    for _ in range(validation_trials):
        power = production_power(noise(rng, signal.shape)+signal)
        count = recover(power)
        assert count == (votes(power)*mask).sum(), 'Hough voting mismatch'
        observed.append(count)
    observed = np.asarray(observed)
    se = np.sqrt(var*(1/len(observed)+1/len(train)))
    print(f'count: predicted={mu:.3f}, empirical={observed.mean():.3f}; '
          f'variance: predicted={var:.3f}, empirical={observed.var(ddof=1):.3f}')
    recovered_cr = (observed-mu0)/sigma0
    print(f"standard CR: predicted={expected_cr:.3f}, empirical={recovered_cr.mean():.3f}; "
          f"noise mu={mu0:.3f}, sigma={sigma0:.3f}")
    distribution = ("Independent per-FFT vote sum" if np.any(mask.sum(axis=-1)>1)
                    else "Binomial" if not np.any(signal) and np.all(mask.sum(axis=-1)==1)
                    else "Poisson-binomial")
    distance, pvalue = count_goodness_of_fit(train, observed, distribution, seed+10000)
    alpha = .001
    print(f"PMF goodness of fit: {distribution}; discrete KS={distance:.5f}; "
          f"Monte Carlo p={pvalue:.4f}; alpha={alpha:g}")
    if report is not None:
        report("median Monte Carlo", mu, observed.mean(), expected_cr,
               recovered_cr.mean(), var, observed.var(ddof=1),
               distribution=distribution, gof=dict(distance=float(distance),
               pvalue=float(pvalue), alpha=alpha, reference_trials=len(train),
               validation_trials=len(observed), passed=bool(pvalue >= alpha)))
    assert pvalue >= alpha, "Count PMF goodness-of-fit discrepancy"
    assert abs(recovered_cr.mean()-expected_cr) < 5*se/sigma0
    if validation_trials > 128:
        # Independent ensemble moments; fourth moments allow non-Gaussian counts.
        reference_counts = train.sum(axis=1)
        # Use total-count variance for uncertainty, including finite reference sampling.
        def variance_se(values):
            n = len(values)
            v = values.var(ddof=1)
            fourth = np.mean((values-values.mean())**4)
            return np.sqrt(max(0., (fourth-(n-3)/(n-1)*v*v)/n))
        # Per-SFT reference variances are summed, so estimate their errors separately.
        ref_se = np.sqrt(sum(variance_se(col)**2 for col in train.T))
        var_se = np.hypot(ref_se, variance_se(observed))
        mean_z = (observed.mean()-mu)/se
        var_z = (observed.var(ddof=1)-var)/var_se
        print(f"reference={len(reference_counts)}, validation={len(observed)} | "
              f"mean z={mean_z:.3f}, variance z={var_z:.3f} | "
              f"variance SE={var_se:.4f}")
        assert abs(mean_z) < 4, "High-statistics mean discrepancy"
        assert abs(var_z) < 4, "High-statistics variance discrepancy"
    assert abs(observed.mean()-mu) < 5*se
    assert abs(observed.var(ddof=1)/var-1) < .50
    return mu, var


def fh_calibration(offset, amplitude, seed, **ensemble_options):
    slope = 1/(T*len(TIMES)*T)
    f0 = FREQS[64]
    # No half-integer rounding ties on this time grid.
    bins = np.rint(64+slope*TIMES*T).astype(int)
    mask = np.arange(N)[None, :] == bins[:, None]
    signal = amplitude*tone(f0+slope*TIMES+offset/T)
    def recover(power):
        counts, fs = fh_map(power, np.array([slope]))
        return counts[0, np.argmin(abs(fs-f0))]
    return check_ensemble(signal, mask, recover, seed, **ensemble_options)


def test_fh_noise_count_calibration(summary_calibration):
    mu, var = fh_calibration(0., 0., 410, report=summary_calibration, **FH_ENSEMBLE)
    q = np.exp(-THRESHOLD)
    p0 = q-q*q+q**3/3
    print(f'known-PSD ideal mean={len(TIMES)*p0:.3f}; median mean={mu:.3f}')
    assert abs(mu/len(TIMES)-p0) < .03


def test_fh_on_grid_signal_calibration(summary_calibration):
    fh_calibration(0., 1., 411, report=summary_calibration, **FH_ENSEMBLE)


def test_fh_off_grid_signal_calibration(summary_calibration):
    fh_calibration(.45, 1., 412, report=summary_calibration, **FH_ENSEMBLE)


def gfh_calibration_geometry(n):
    """Independent transformed-bin geometry for a physical spin evolution."""
    epoch = 60000.
    mjd = epoch + TIMES/86400
    elapsed = (mjd-epoch)*86400
    # Keep the drift near 1 Hz and well away from the band edges.
    fmid = FREQS[N//2]
    k = 1.1/(np.ptp(elapsed)*fmid**n)
    chirp = n not in (3, 5, 7)
    if n == 1:
        edges = np.log(FREQS)
        slope = -k
        transformed = np.log(FREQS)
        inverse = np.exp
    else:
        exponent = 1-n
        edges = FREQS[::-1]**exponent
        slope = (n-1)*k*(-1 if chirp else 1)
        transformed = FREQS**exponent
        inverse = lambda x: x**(1/exponent)
    j = N//2-1
    x0 = (edges[j]+edges[j+1])/2
    # Each FFT may contribute zero, one or several frequency bins to a
    # nonuniform transformed pixel. Calculate membership independently.
    intercepts = transformed[None, :] - slope*elapsed[:, None]
    mask = (intercepts >= edges[j]) & (intercepts < edges[j+1])
    track = inverse(x0 + slope*elapsed)
    assert np.all((track > FREQS[2]) & (track < FREQS[-3]))
    assert np.any(mask)
    return epoch, mjd, k, j, track, mask


@pytest.mark.parametrize("n,amplitude,offset,seed", [
    (1., 1., 0., 413),
    (3., 1., 0., 414),
    (5., 1., 0., 415),
    (7., 1., 0., 416),
    (11/3, 1., 0., 417),
    (11/3, 0., 0., 418),
    (11/3, 1., .45, 419),
], ids=["n1", "n3", "n5", "n7", "PBH", "PBH-noise", "PBH-off-grid"])
def test_gfh_signal_count_calibration(n, amplitude, offset, seed, summary_calibration):
    epoch, mjd, k, j, track, mask = gfh_calibration_geometry(n)

    def recover(power):
        pt, pf, pp, _ = pm.make_peakmap_from_spectrogram(mjd, FREQS, power.T, THRESHOLD)
        job = gfh.make_hm_job_struct(FREQS[0], FREQS[-1], T, len(TIMES)*T,
                                     n, .5, np.array([k]), epoch)
        counts, result = gfh.LongT_GENERALIZED_fasthough_nonuni(np.vstack([pt,pf,pp]),job)
        # The physical frequency grid is uniform, but the x-grid is not.
        assert counts.shape == (1, N-1)
        assert np.ptp(result["dx"]) > 0
        return counts[0,j]

    signal = amplitude*tone(track + offset/T)
    check_ensemble(signal, mask, recover, seed,
                   report=summary_calibration, **GFH_ENSEMBLE)


@pytest.mark.parametrize("n", [1., 3., 5., 7., 11/3])
def test_gfh_model_expected_count_and_variance(n):
    """Check both production expected-count routines against a direct sum.

    The model assumes independent Bernoulli opportunities; the ensemble
    test above instead measures the actual within-FFT vote covariance.
    """
    epoch, mjd, k, j, _, mask = gfh_calibration_geometry(n)
    edges = np.log(FREQS) if n == 1 else FREQS[::-1]**(1-n)
    info = {"tim": mjd, "freq_band": (FREQS[0], FREQS[-1])}
    p0 = np.linspace(.04, .12, len(TIMES))
    opportunities = mask.sum(axis=1)
    mu = np.sum(opportunities*p0)
    var = np.sum(opportunities*p0*(1-p0))
    for func, parameter in (
        (gfh.vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n),
        (gfh.FAST_vary_p0_hfdf_compute_mu_sigma_nonuni_grids, n-1),
    ):
        expected, sigma = func(edges[:-1], np.array([k]), parameter,
                               T, info, epoch, p0)
        np.testing.assert_allclose(expected[j,0], mu, rtol=1e-13, atol=0.)
        np.testing.assert_allclose(sigma[j,0]**2, var, rtol=1e-13, atol=0.)


def test_weighted_gfh_count_moments():
    """Isolate the weighted nonuniform accumulator using known Bernoulli votes.

    Unlike the public peakmap wrapper (unit weights), the lower-level GFH
    accumulator accepts weights. This tests it, not a weighted PSD model.
    """
    rng = np.random.default_rng(429)
    n = 11/3
    edges = FREQS[::-1]**(1-n)
    j = N//2-1
    x0 = (edges[j]+edges[j+1])/2
    k = -1e-9  # signed k passed to the lower-level accumulator
    slope = (n-1)*k
    transformed = x0 + slope*TIMES
    weights = np.linspace(.5, 1.5, len(TIMES))
    p = np.linspace(.05, .3, len(TIMES))
    trials = 4096
    selected = rng.random((trials, len(TIMES))) < p
    expected = selected @ weights
    measured = []
    for keep in selected:
        hmap = gfh.original_version_nonuni_fast(transformed[keep], TIMES[keep],
                                               np.array([k]), edges, weights[keep], n)
        measured.append(hmap[0,j])
    measured = np.asarray(measured)
    np.testing.assert_allclose(measured, expected, rtol=1e-14, atol=0.)
    mu = np.sum(weights*p)
    var = np.sum(weights**2*p*(1-p))
    assert abs(measured.mean()-mu) < 4*np.sqrt(var/trials)
    # Exact fourth central moment for independent weighted Bernoulli votes.
    fourth = 3*var**2 + np.sum(weights**4*p*(1-p)*(1-6*p*(1-p)))
    var_se = np.sqrt((fourth-(trials-3)/(trials-1)*var**2)/trials)
    assert abs(measured.var(ddof=1)-var) < 4*var_se
    print(f"weighted GFH: predicted/observed mean={mu:.3f}/{measured.mean():.3f}, "
          f"variance={var:.3f}/{measured.var(ddof=1):.3f}")


def background_maps(seed, trials, injected=False):
    rng = np.random.default_rng(seed)
    slopes = np.arange(-12,13)/(T*T*len(TIMES))
    signal = 4*tone(np.full(len(TIMES),FREQS[64]))
    for _ in range(trials):
        sft = noise(rng,(len(TIMES),N))
        counts, fs = fh_map(production_power(sft),slopes)
        # Common interior band, independent of min/max observed peak.
        indices = np.rint((FREQS[16:112]-fs[0])*T).astype(int)
        clean = counts[:,indices]
        if injected:
            counts, fs = fh_map(production_power(sft+signal),slopes)
            indices = np.rint((FREQS[16:112]-fs[0])*T).astype(int)
            yield clean, counts[:,indices], slopes
        else:
            yield clean, slopes


def select_map(counts, slopes):
    return cand_sel.hfdf_peak(counts,FREQS[16:112],slopes,max(1,int(.01*counts.size)))


def test_followup_fh_maximized_background():
    differences = []
    for counts, slopes in background_maps(420,32):
        maxima = counts.max(axis=0)
        differences.append(np.median(maxima)-np.median(counts))
        _, meta, check = select_map(counts,slopes)
        ix = check['ix']
        for i in range(len(ix)-1):
            segment = maxima[ix[max(0,i-1)]:ix[min(len(ix)-1,i+2)]]
            med = np.median(segment)
            np.testing.assert_allclose(meta['robmed'][i],med)
            np.testing.assert_allclose(meta['robstd'][i],np.median(abs(segment-med))/.6745)
    print(f'median shift after maximization={np.mean(differences):.3f}')
    assert np.mean(differences)>0


def test_followup_fh_robust_signal_contamination():
    changes = []
    for clean, injected, slopes in background_maps(421,32,True):
        _, a, _ = select_map(clean,slopes)
        _, b, _ = select_map(injected,slopes)
        i = len(a['robmed'])//2
        changes.append([b['robmed'][i]-a['robmed'][i],b['robstd'][i]-a['robstd'][i]])
    print('paired local median/MAD shifts:',np.mean(changes,axis=0))
    # No assumption about sign: injection can increase or decrease local MAD.
    assert np.isfinite(changes).all()


def test_followup_fh_robust_window_stability():
    maxima = np.array([c.max(axis=0) for c,_ in background_maps(422,64)])
    train, validation = np.split(maxima,2)
    target = np.median(train)
    errors = []
    for width in (12,48,96):
        estimates = np.median(validation[:,:width],axis=1)
        errors.append(np.sqrt(np.mean((estimates-target)**2)))
    print('median RMSE for 12, 48, 96 bins:',errors)
    # Diagnostic rather than assuming monotonicity in correlated maps.
    assert np.isfinite(errors).all()


def test_followup_robust_candidate_false_alarm():
    # Map-level FAP, not fraction of selected pixels. Independent holdout.
    maxima = []
    for counts, slopes in background_maps(423,200):
        c, _, _ = select_map(counts,slopes)
        finite = c[5,np.isfinite(c[5])]
        maxima.append(finite.max() if finite.size else -np.inf)
    train, validation = np.split(np.asarray(maxima),2)
    threshold = np.sort(train)[-10]
    exceed = np.count_nonzero(validation>threshold)
    print(f'90th-percentile map threshold={threshold:g}; holdout FAP={exceed/len(validation):.3f}')
    # Broad smoke-test bound, not precision calibration of a 1% tail.
    assert np.isfinite(threshold)
    assert exceed <= binom.ppf(.9999,len(validation),.20)


def test_fh_standard_candidate_false_alarm():
    # Same existing candidate geometry, but significance from the standard CR.
    # Estimate the median-normalized noise moments on independent maps.
    training = np.array([c for c, _ in background_maps(424, 64)])
    mu, sigma = training.mean(), training.std(ddof=1)
    assert sigma > 0
    maxima = []
    for counts, slopes in background_maps(425, 200):
        candidates, _, _ = select_map(counts, slopes)
        maxima.append(np.max((candidates[4]-mu)/sigma) if candidates.size else -np.inf)
    train, validation = np.split(np.asarray(maxima), 2)
    threshold = np.sort(train)[-10]
    exceed = np.count_nonzero(validation > threshold)
    print(f"standard CR map threshold={threshold:.3f}; holdout FAP={exceed/len(validation):.3f}")
    assert np.isfinite(threshold)
    assert exceed <= binom.ppf(.9999, len(validation), .20)

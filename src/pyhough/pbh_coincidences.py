"""BinaryGFH-v2 H/L coincidences (MATLAB pbh_coincidences_old convention).

Candidate matrices have shape (17, N), as returned by PyHough. Candidate 1
is L1 and candidate 2 is H1 in the search driver. Distances use H1 local
dx and dk; the search window uses L1 job_info.dx (or df).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


def candidate_matrix(cand):
    """Normalize a MAT singleton/empty candidate array; drop zero padding."""
    a = np.asarray(cand, dtype=float)
    if not a.size:
        return np.empty((17, 0))
    if a.ndim == 1 and a.size == 17:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] != 17:
        raise ValueError("Expected candidate matrix with shape (17, N)")
    a = a[:, np.any(a != 0, axis=0)]
    if not np.all(np.isfinite(a)):
        raise ValueError("Nonfinite candidate fields")
    return a


def shift_cand_parms(cand, offset):
    """Shift x, reference MJD, f and fdot by offset seconds; preserve k sign."""
    a = candidate_matrix(cand).copy()
    if not a.shape[1]:
        return a
    n, df = a[6, 0], a[10, 0]
    if n <= 1 or df <= 0 or not np.all(a[6] == n) or not np.all(a[10] == df):
        raise ValueError("Expected a common inspiral braking index and positive df")
    if abs(offset) > 1 / df:
        a[0] -= (n-1)*abs(a[3])*offset
        if np.any(a[0] <= 0):
            raise ValueError("Epoch shift reaches/passes inspiral coalescence")
        a[8] += offset / 86400
        a[13] = a[0]**(-1/(n-1))
        a[14] = a[3]*a[13]**n
    return a


def pbh_coincidences(cand1, cand2, distance, job_info):
    """Return all ordered pairs within distance (inclusive), at epoch 2.

    Output cand1 is shifted back to its original epoch, just as in MATLAB.
    The d array is measured at epoch 2. Empty results have shape (17, 0).
    """
    a, b = candidate_matrix(cand1), candidate_matrix(cand2)
    distance = float(distance)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("distance must be finite and nonnegative")
    result = dict(cand1=np.empty((17, 0)), cand2=np.empty((17, 0)),
                  d=np.empty(0), dist=distance, kepoch=1)
    if not a.shape[1] or not b.shape[1]:
        return result
    if not np.all(a[8] == a[8, 0]) or not np.all(b[8] == b[8, 0]):
        raise ValueError("Each detector candidate file must have one epoch")
    if np.any(b[[7, 12]] <= 0):
        raise ValueError("Candidate H1 dx and dk must be positive")
    dx = np.asarray(job_info["dx"] if "dx" in job_info else job_info["df"])
    if not dx.size or np.any(~np.isfinite(dx)) or np.any(dx <= 0):
        raise ValueError("Invalid job_info dx/df")
    offset = 86400*(b[8, 0]-a[8, 0])
    a = shift_cand_parms(a, offset)
    a = a[:, np.argsort(a[0], kind="stable")]
    b = b[:, np.argsort(b[0], kind="stable")]
    window = distance*np.max(dx)
    # MATLAB includes the predecessor and successor of the search window.
    lo = np.maximum(0, np.searchsorted(b[0], a[0]-window, side="right")-1)
    hi = np.minimum(b.shape[1]-1, np.searchsorted(b[0], a[0]+window, side="left"))
    ii, jj, dd = [], [], []
    for i, (left, right) in enumerate(zip(lo, hi)):
        j = np.arange(left, right+1)
        d = np.sqrt(((a[0,i]-b[0,j])/b[12,j])**2 +
                    ((a[3,i]-b[3,j])/b[7,j])**2)
        keep = d <= distance
        ii.extend([i]*int(keep.sum()))
        jj.extend(j[keep])
        dd.extend(d[keep])
    if ii:
        result.update(cand1=shift_cand_parms(a[:, ii], -offset),
                      cand2=b[:, jj], d=np.asarray(dd))
    return result


def match_candidate_files(directory, duration, lag=0):
    """Pair L(t) to H(t+lag*duration), using actual MAT t00 metadata."""
    directory = Path(directory)
    if duration <= 0 or int(lag) != lag:
        raise ValueError("Require positive duration and integer lag")

    def index(det):
        files = {}
        for path in sorted(directory.glob(f"{det}_cand_*.mat")):
            t = float(loadmat(path, variable_names=["t00"], simplify_cells=True)["t00"])
            if not np.isfinite(t) or t in files:
                raise ValueError(f"Invalid or duplicate {det} epoch: {path}")
            files[t] = path
        return files

    l, h = index("L"), index("H")
    return [(t, t+lag*duration, l[t], h[t+lag*duration])
            for t in sorted(l) if t+lag*duration in h]


def run_directory(directory, output, duration, lag=0, distance=3):
    """Run one configuration of MATLAB-v7-compatible candidate files.

    Writes a MATLAB-readable COIN file only if coincidences exist and
    output is not None. Load
    errors/metadata inconsistencies fail loudly rather than losing exposure.
    """
    pairs = match_candidate_files(directory, duration, lag)
    coins, spectra, epochs = [], [], []
    metadata = {}
    keys = ("minf", "maxf", "Mcmin", "Mcmax", "TFFT", "run", "which_hough",
            "rootkcand", "fap")
    print(f"  {'Matched time windows':<23} : {len(pairs):,}",flush=True)
    print("\nMatching candidate pairs",flush=True)
    print("------------------------",flush=True)
    for i,(tl, th, lp, hp) in enumerate(pairs,1):
        print(f"  [{i}/{len(pairs)}] L1 GPS {tl:.6f} / H1 GPS {th:.6f}",flush=True)
        l, h = (loadmat(p, simplify_cells=True) for p in (lp, hp))
        for key in keys:
            if not np.array_equal(l[key], h[key]) or (key in metadata and
                    not np.array_equal(l[key], metadata[key])):
                raise ValueError(f"Mismatched configuration field {key}")
        if l["dur"] != duration or h["dur"] != duration:
            raise ValueError("Candidate duration does not match requested duration")
        metadata.update({key: l[key] for key in keys})
        coin = pbh_coincidences(l["cand2"], h["cand2"], distance, l["job_info"])
        if not coin["d"].size:
            print("    Result: no coincidences", flush=True)
            continue
        print(f"    Result: {coin['d'].size} coincident pair(s)", flush=True)
        ls, hs = l["Sn_fs"], h["Sn_fs"]
        if not np.array_equal(ls["fss"], hs["fss"]):
            raise ValueError("H/L noise frequency grids differ")
        spectra.append(dict(Sn_arth=(np.asarray(ls["Sn_arth"])+hs["Sn_arth"])/2,
                            fss=ls["fss"]))
        coins.append(coin)
        epochs.append((tl, th))
        metadata["job_info"] = l["job_info"]
        for key in ("where_am_i", "outdir"):
            if key in l:
                metadata[key] = l[key]
    print("\nCoincidence summary\n-------------------",flush=True)
    for label,value in (("Time windows processed",len(pairs)),
                        ("Windows with coincidences",len(coins)),
                        ("Windows without coins",len(pairs)-len(coins)),
                        ("Coincident candidate pairs",sum(c["d"].size for c in coins))):
        print(f"  {label:<27} : {value:,}",flush=True)
    if pairs:
        print(f"  {'Coincidence fraction':<27} : {len(coins)/len(pairs):.2%}",flush=True)
    if coins and output is not None:
        # Structured array => MATLAB struct array, not a cell array.
        arr = np.empty((1, len(coins)), dtype=[(k, object) for k in coins[0]])
        cells = np.empty((1, len(coins)), dtype=object)
        for i, coin in enumerate(coins):
            for k, v in coin.items():
                arr[k][0,i] = v
            cells[0,i] = spectra[i]
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        savemat(output, dict(metadata, coins=arr, fs_vs_Sn=cells,
                coin_t0s=np.asarray(epochs), dur=duration, lag=lag,
                num_coin_files=len(pairs), N_pairs_to_test=len(pairs),
                num_coincidence_times=len(coins), num_no_coin=len(pairs)-len(coins),
                num_load_errors=0), long_field_names=True)
        print("  Output status               : COIN file saved",flush=True)
    elif output is None:
        print("  Output status               : NO FILES SAVED",flush=True)
    else:
        print("  Output status               : No COIN file written",flush=True)
    return coins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_dir")
    parser.add_argument("output")
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--distance", type=float, default=3)
    args = parser.parse_args()
    run_directory(args.candidate_dir, args.output, args.duration, args.lag, args.distance)


if __name__ == "__main__":
    main()

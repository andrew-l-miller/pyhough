import numpy as np
from scipy.io import savemat, loadmat

from pyhough.pbh_coincidences import (
    pbh_coincidences, shift_cand_parms, match_candidate_files, run_directory,
)


def candidates(x, k=1e-10, epoch=60000.):
    x = np.asarray(x)
    a = np.zeros((17, x.size))
    a[0], a[3], a[6], a[7], a[8] = x, k, 11/3, 1e-11, epoch
    a[9], a[10], a[12] = 314., 2., 1e-8
    a[13] = x**(-1/(11/3-1))
    a[14] = a[3]*a[13]**a[6]
    return a


def test_all_pairs_and_boundary():
    # Exactly representable x spacing for inclusive distance and one-to-many.
    a, b = candidates([2**-16]), candidates([2**-16+2**-24, 2**-16, 2**-16-2**-24])
    b[12] = 2**-24
    r = pbh_coincidences(a, b, 1, {"dx": b[12]})
    np.testing.assert_array_equal(r["d"], [1, 0, 1])
    np.testing.assert_array_equal(r["cand2"][0], sorted(b[0]))
    assert r["cand1"].shape == (17, 3)


def test_epoch_shift_and_local_metric():
    a = candidates([2e-6, 3e-6])
    b = shift_cand_parms(a, 10)
    dt = 86400*(b[8,0]-a[8,0])
    b = shift_cand_parms(a, dt)
    b[8] = a[8]+dt/86400
    b[3,0] += b[7,0]*0.5
    r = pbh_coincidences(a, b, 1, {"dx": 1e-8})
    np.testing.assert_allclose(r["d"], [.5, 0], atol=1e-10)
    np.testing.assert_allclose(r["cand1"], a, rtol=1e-10)
    np.testing.assert_array_equal(shift_cand_parms(a, .5), a)


def test_empty_and_no_match():
    a = candidates([2e-6])
    for b in (np.empty((17,0)), candidates([8e-6])):
        r = pbh_coincidences(a,b,3,{"dx": 1e-8})
        assert r["cand1"].shape == (17,0) and r["d"].size == 0


def test_file_pairing_and_mat_output(tmp_path):
    common = dict(minf=71, maxf=169, Mcmin=.069, Mcmax=.1, TFFT=.5,
                  run="O4a", which_hough="gfh_nonuni", rootkcand=1, fap=.001,
                  dur=314, cand2=candidates([2e-6]),
                  job_info={"dx": 1e-8}, Sn_fs={"Sn_arth": [2., 4.], "fss": [71,73]})
    for det,t in (("L",1000), ("H",1000), ("H",1314), ("L",9000)):
        savemat(tmp_path/f"{det}_cand_{t}.mat", dict(common,t00=t))
    assert [(a,b) for a,b,*_ in match_candidate_files(tmp_path,314,0)] == [(1000,1000)]
    assert [(a,b) for a,b,*_ in match_candidate_files(tmp_path,314,1)] == [(1000,1314)]
    output = tmp_path/"COIN_test.mat"
    run_directory(tmp_path,output,314)
    m = loadmat(output,simplify_cells=True)
    np.testing.assert_array_equal(m["coin_t0s"], [1000,1000])
    assert m["coins"]["d"] == 0

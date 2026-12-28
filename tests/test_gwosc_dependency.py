"""Confirm PyHough consumes files from the standalone GWOSC-CW package."""
import numpy as np
from gwosc_cw.sfdb import write_sfdb_record, index_sfdb, sfdb_read_an_FFT
from create_sfdbs.read_sfdb import sfdb_read_an_FFT as legacy_reader
from pyhough.inject import read_sfdb_velocities


def test_gwosc_native_writer_to_pyhough(tmp_path):
    assert legacy_reader is sfdb_read_an_FFT
    h = dict(endian=1., detector=2, gps_sec=1368983715, gps_nsec=250000000,
             tbase=2., firstfrind=0, nsamples=8, red=2, typ=0, n_flag=0.,
             einstein=0., mjdtime=60000., nfft=1, wink=0, normd=.0625,
             normw=1., frinit=0., tsamplu=.125, deltanu=.5,
             vx_eq=1e-4, vy_eq=2e-5, vz_eq=-3e-5,
             px_eq=100., py_eq=200., pz_eq=300., n_zeroes=0,
             sat_howmany=0., spare1=0., spare2=0., spare3=0.,
             spare4=0., spare5=0., spare6=0., lavesp=2, spare8=0, spare9=0)
    path = tmp_path / "generated.SFDB09"
    with path.open("wb") as f:
        write_sfdb_record(f, h, [1.,2.], [3.,4.], np.arange(8)+1j)
    assert index_sfdb(path)[0].gps_nsec == 250000000
    np.testing.assert_array_equal(read_sfdb_velocities([path]),
                                  [[1e-4,2e-5,-3e-5]])

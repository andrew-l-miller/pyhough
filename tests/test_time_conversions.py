import numpy as np
import pytest
from pyhough import time_conversions as tc, obs_runs


def test_gps_epoch_and_j2000():
    assert tc.utc2gps("1980-01-06T00:00:00") == pytest.approx(0)
    assert tc.gps2mjd(0) == pytest.approx(44244.0)
    assert tc.mjuliandate(2000, 1, 1, 12, 0, 0) == pytest.approx(51544.5)
    assert tc.gmst(51544.5) == pytest.approx(18.697374558, abs=1e-7)


def test_gps_mjd_round_trip_away_from_leap_transitions():
    gps = np.array([0.0, 1e8, 1e9, 1.3e9, 1.4e9])
    np.testing.assert_allclose(tc.mjd2gps(tc.gps2mjd(gps)), gps, atol=2e-6, rtol=0)
    assert np.all((tc.gmst(tc.gps2mjd(gps)) >= 0) & (tc.gmst(tc.gps2mjd(gps)) < 24))


@pytest.mark.parametrize("name", ["O3", "O4a", "O4b", "O4ab"])
def test_observing_run_science_segment_validation(name):
    run = obs_runs.get_obs_run(name)
    assert run.gps_end > run.gps_start
    obs_runs.check_science_segments_match_run(
        np.array([[run.gps_start, run.gps_end]]), name
    )
    with pytest.raises(ValueError, match="start before"):
        obs_runs.check_science_segments_match_run(
            np.array([[run.gps_start - 1, run.gps_end]]), name
        )
    with pytest.raises(ValueError, match="end after"):
        obs_runs.check_science_segments_match_run(
            np.array([[run.gps_start, run.gps_end + 1]]), name
        )

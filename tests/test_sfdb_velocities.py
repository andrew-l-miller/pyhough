"""SFDB detector velocity regression checks (no PyFstat or real data needed)."""
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from pyhough.inject import read_sfdb_velocities, sfdb_detector_velocity


@pytest.mark.parametrize("velocity", [(0., 0., 0.), (1e-153, 0., 0.),
                                     (float("nan"), 0., 0.), (30., 0., 0.)])
def test_bad_sfdb_velocity(velocity):
    h = SimpleNamespace(gps_sec=1369185055,
                        vx_eq=velocity[0], vy_eq=velocity[1], vz_eq=velocity[2])
    with pytest.raises(ValueError, match="Invalid SFDB detector velocity"):
        sfdb_detector_velocity(h)


def test_read_velocities_in_file_and_record_order(tmp_path):
    # Tiny SFDB09 records with gaps and deliberately nonchronological file order.
    def record(gps, velocity):
        return (struct.pack("<diiidii", 1., 1, gps, 0, 1., 0, 1)
                + struct.pack("<iiffdii", 1, 0, 0., 0., 60088., 1, 0)
                + struct.pack("<ffddd", 1., 1., 0., .5, 1.)
                + struct.pack("<6d", *velocity, 0., 0., 0.)
                + struct.pack("<iddddfffiii", 0, 0., 0., 0., 0., 0., 0., 0., 0, 0, 0)
                + struct.pack("<4f", 1., 1., 0., 0.))

    v1, v2, v3 = (9e-5, 0., 0.), (0., 1e-4, 0.), (0., 0., -1.1e-4)
    a, b = tmp_path / "a.SFDB09", tmp_path / "b.SFDB09"
    a.write_bytes(record(1369185055, v1) + record(1369189000, v2))
    b.write_bytes(record(1369185050, v3))
    np.testing.assert_array_equal(read_sfdb_velocities([b, a]), [v3, v1, v2])

import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import sys
import os

import numpy as np

from pyhough import physics, pm, sfts


class GPS:
    def __init__(self, seconds, nanos=0):
        self.gpsSeconds = int(seconds)
        self.gpsNanoSeconds = nanos

    def __float__(self):
        return float(self.gpsSeconds) + self.gpsNanoSeconds*1e-9


class TestHardwareSFTHelpers(unittest.TestCase):
    def test_science_mask_matches_original(self):
        # Unsorted overlapping segments, a gap, exact edges and an empty mask.
        segments = [(20, 30), (0, 10), (5, 8)]
        times = np.array([1, 2, 5, 8, 9, 15, 22, 28, 29])
        expected = [any(a <= t-2 and t+2 <= b for a,b in segments) for t in times]
        np.testing.assert_array_equal(sfts.science_mask(times, 4, segments), expected)
        self.assertFalse(sfts.science_mask(times, 4, []).any())

    def test_trim_matches_notebook(self):
        spectra = np.ones((4, 7), dtype=complex)*1e-23
        noise = np.ones((4,7))*1e-23
        noise[0,0] = 0                # edge is dropped, row remains
        noise[1,3] = 0                # invalid interior noise
        spectra[2,4] = np.nan          # invalid spectrum
        times = np.arange(4)
        freqs = np.arange(7)
        velocities = np.arange(12).reshape(4,3)
        inside = slice(1,-1)
        good = np.isfinite(spectra[:,inside]).all(axis=1) & (
            np.isfinite(noise[:,inside]) & (noise[:,inside] > 0)).all(axis=1)
        a,b,c,d,e = sfts.trim_sfts(times,freqs,spectra,velocities,noise,3)
        for actual, expected in zip((a,b,c,d,e), (times[good],freqs[inside],
                spectra[good,inside],velocities[good],noise[good,inside])):
            np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal((abs(c)**2/e**2).T,
                                      (abs(spectra[good,inside])**2/noise[good,inside]**2).T)
        # Width one keeps the complete band.
        self.assertEqual(sfts.trim_sfts(times,freqs,
                         np.ones_like(spectra),velocities,np.ones_like(noise),1)[1].size, 7)

    def test_linear_track_and_doppler(self):
        times = np.array([100., 200., 400.])
        velocities = np.array([[1e-4,2e-5,0.], [0.,2e-4,3e-5], [-1e-4,0.,2e-5]])
        sky = pm.astro2rect([1., -.2], 1)
        expected = 145.4 - 6.73e-9*(times-100)
        track = physics.cw_frequency(times,145.4,-6.73e-9,100)
        np.testing.assert_array_equal(track,expected)
        detector = pm.apply_doppler(track,sky,velocities.T)
        np.testing.assert_array_equal(detector, track*(1+velocities@sky))
        np.testing.assert_allclose(pm.remove_doppler(detector,sky,velocities.T),track)

    def test_read_midpoints_sorting_and_complex128(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            days = [root/"day2", root/"day1"]
            for d in days:
                d.mkdir()
                (d/"file.sft").touch()
            def load(pattern, *_):
                gps = 2000 if "day2" in pattern else 100
                row = NS(epoch=GPS(gps), f0=145, deltaF=1/1800, name="L1",
                         data=NS(data=np.array([1e-23+2e-23j],dtype=np.complex64)))
                return NS(length=1,data=[NS(length=1,data=[row])])
            def states(timestamps, detector, ephem, offset):
                self.assertEqual(detector, "L1")
                rows = [NS(tGPS=float(gps)+offset,
                           vDetector=NS(data=[(float(gps)+offset)/1e8,0,0]))
                        for gps in timestamps.data]
                return NS(length=len(rows), data=rows)
            def ephem(earth,sun):
                self.assertEqual(Path(earth).parent,root)
                self.assertEqual(Path(sun).parent,root)
                return object()
            lalpulsar = NS(InitBarycenter=ephem,SFTdataFind=lambda pattern,_:pattern,
                           LoadMultiSFTs=load, GetDetectorStates=states,
                           GetSiteInfo=lambda name:name,
                           CreateTimestampVector=lambda n:NS(data=[None]*n))
            with patch.dict(sys.modules,{"lalpulsar":lalpulsar, "lal":NS(LIGOTimeGPS=GPS)}):
                # No ephemeris or detector state access when reading alone.
                with patch.object(lalpulsar, "InitBarycenter", side_effect=AssertionError("ephemeris")):
                    rtimes, rfreqs, rspectra = sfts.read_sfts(days,"L1",1800)
                    self.assertEqual(sfts.read_sfts(days[:1],"L1",1800)[0].size,1)

                times,freqs,spectra,velocities = sfts.load_sfts(days,"L1",1800,ephem_dir=root)
                with self.assertRaisesRegex(ValueError,"non-overlapping"):
                    sfts.load_sfts([days[0],days[0]],"L1",1800,ephem_dir=root)
                with self.assertRaisesRegex(ValueError,"Wrong SFT detector"):
                    sfts.load_sfts(days,"H1",1800,ephem_dir=root)
            np.testing.assert_array_equal(times,[1000,2900])
            np.testing.assert_array_equal(freqs,[145])
            self.assertEqual(spectra.dtype,np.complex128)
            self.assertTrue(np.all(abs(spectra)**2 > 0))
            np.testing.assert_array_equal(velocities[:,0],[1e-5,2.9e-5])
            for actual, expected in zip((times,freqs,spectra),(rtimes,rfreqs,rspectra)):
                np.testing.assert_array_equal(actual, expected)

    def test_arbitrary_gps_velocity_and_order(self):
        # Fractional GPS input retains nanoseconds, even at large GPS values.
        times = [GPS(1239000000, 123), GPS(1238000000, 456)]
        def states(timestamps, detector, ephem, offset):
            self.assertEqual(detector, "H1")
            self.assertEqual(offset, 0)
            self.assertEqual([t.gpsNanoSeconds for t in timestamps.data], [123,456])
            return NS(length=2, data=[NS(tGPS=t, vDetector=NS(data=[i,0,0]))
                                      for i,t in enumerate(timestamps.data)])
        fake = NS(GetSiteInfo=lambda name:name, InitBarycenter=lambda *a:None,
                  CreateTimestampVector=lambda n:NS(data=[None]*n), GetDetectorStates=states)
        with patch.dict(sys.modules,{"lalpulsar":fake, "lal":NS(LIGOTimeGPS=GPS)}):
            np.testing.assert_array_equal(sfts.detector_velocities(times,"H1"), [[0,0,0],[1,0,0]])
            self.assertEqual(sfts.detector_velocities([],"H1").shape,(0,3))
            with self.assertRaises(ValueError):
                sfts.detector_velocities([np.nan],"H1")

    def test_independent_band_trimming_and_validity(self):
        f = np.arange(5)
        spectra = np.ones((2,5), dtype=complex)
        noise = np.ones((2,5))
        noise[0,0] = 0
        noise[1,2] = np.inf
        self.assertFalse(sfts.valid_sft_mask(spectra, noise).any())
        f2, s2, n2 = sfts.trim_band_edges(f,spectra,noise,3)
        np.testing.assert_array_equal(f2,[1,2,3])
        np.testing.assert_array_equal(sfts.valid_sft_mask(s2,n2),[True,False])
        self.assertEqual(s2.shape,(2,3))
        with self.assertRaises(ValueError):
            sfts.trim_band_edges(f,spectra,noise,2)


@unittest.skipUnless(os.environ.get("PYHOUGH_SFT_TEST_DIR"),
                     "Set PYHOUGH_SFT_TEST_DIR to compare against real LALSuite SFTs")
class TestRealLALVelocityRegression(unittest.TestCase):
    def test_midpoints_against_original_lal_call(self):
        import lalpulsar
        directory = Path(os.environ["PYHOUGH_SFT_TEST_DIR"]).resolve()
        detector = os.environ.get("PYHOUGH_SFT_TEST_DETECTOR","L1")
        duration = float(os.environ.get("PYHOUGH_SFT_TEST_DURATION","1800"))
        ephem_dir = os.environ.get("PYHOUGH_SFT_EPHEM_DIR")
        catalog = lalpulsar.SFTdataFind(str(directory/"*.sft"),None)
        multi = lalpulsar.LoadMultiSFTs(catalog,-1,-1)
        old = lalpulsar.GetMultiDetectorStatesFromMultiSFTs(
            multi, sfts._load_ephemerides(ephem_dir), duration/2)
        rows = old.data[0]
        expected = sorted((float(rows.data[i].tGPS),
                           np.array(rows.data[i].vDetector.data, dtype=float))
                          for i in range(rows.length))
        times, freqs, spectra, velocities = sfts.load_sfts(
            [directory], detector, duration, ephem_dir=ephem_dir)
        np.testing.assert_allclose(times,[t for t,_ in expected],atol=1e-6,rtol=0)
        np.testing.assert_allclose(velocities,[v for _,v in expected],atol=1e-15,rtol=0)
        t, f, x = sfts.read_sfts([directory],detector,duration)
        for actual, reference in zip((times,freqs,spectra),(t,f,x)):
            np.testing.assert_array_equal(actual,reference)

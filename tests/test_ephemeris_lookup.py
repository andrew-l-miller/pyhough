"""Regression tests for Conda, pip and LAL's native ephemeris lookup."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pyhough import sfts


class TestEphemerisLookup(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.init = Mock(return_value=object())
        self.pypi = Mock(side_effect=lambda body, _: self.root / body /
                         f"{body}00-40-DE405.dat.gz")
        self.modules = {"lalpulsar": SimpleNamespace(InitBarycenter=self.init),
                        "solar_system_ephemerides": SimpleNamespace(body_ephemeris_path=self.pypi)}

    def test_separate_pip_directories(self):
        for body in ("earth", "sun"):
            path = self.root / body / f"{body}00-40-DE405.dat.gz"
            path.parent.mkdir()
            path.touch()
        with patch.dict(sys.modules, self.modules), patch.object(sys, "prefix", self.tmp.name):
            self.assertIs(sfts._load_ephemerides(None), self.init.return_value)
        self.init.assert_called_once_with(
            str((self.root / "earth/earth00-40-DE405.dat.gz").resolve()),
            str((self.root / "sun/sun00-40-DE405.dat.gz").resolve()))

    def test_conda_and_explicit_directory_take_precedence(self):
        conda = self.root / "share/lalpulsar"
        conda.mkdir(parents=True)
        for body in ("earth", "sun"):
            (conda / f"{body}00-40-DE405.dat.gz").touch()
        with patch.dict(sys.modules, self.modules), patch.object(sys, "prefix", self.tmp.name):
            sfts._load_ephemerides(None)
            self.init.assert_called_once_with(str(conda / "earth00-40-DE405.dat.gz"),
                                              str(conda / "sun00-40-DE405.dat.gz"))
            sfts._load_ephemerides(self.root)
            self.init.assert_called_with(str(self.root / "earth00-40-DE405.dat.gz"),
                                         str(self.root / "sun00-40-DE405.dat.gz"))
        self.pypi.assert_not_called()

    def test_native_lookup_without_data_package(self):
        self.modules["solar_system_ephemerides"] = None
        with patch.dict(sys.modules, self.modules), patch.object(sys, "prefix", self.tmp.name):
            sfts._load_ephemerides(None)
        self.init.assert_called_once_with("earth00-40-DE405.dat.gz", "sun00-40-DE405.dat.gz")

    def test_missing_pip_files_fall_back_to_lal(self):
        with patch.dict(sys.modules, self.modules), patch.object(sys, "prefix", self.tmp.name):
            sfts._load_ephemerides(None)
        self.init.assert_called_once_with("earth00-40-DE405.dat.gz", "sun00-40-DE405.dat.gz")

"""Test the tutorial's public-data convenience wrapper without network or LAL."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pyhough import sfts


class TestPrepareSFTs(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.day_dir = root / "day"
        self.day_dir.mkdir()
        (self.day_dir / "one.sft").touch()
        self.start = 1238166018
        self.science = ((self.start, self.start + 7200),)
        self.usable = ((self.start, self.start + 3600),)
        self.days = [self.day_dir]
        self.result = (self.science, self.usable, self.days)
        self.settings = dict(
            run="O3a", detector="L1", gps_start=self.start, n_days=2,
            selection="hardware_injection", sft_duration=1800,
            start_freq=145.0, band=1.0, outdir=root / "out",
            cache_dir=root / "cache",
        )
        for name, target, value in (
            ("release", "gwosc_cw.sft_release.prepare_sfts_from_release", self.result),
            ("segments", "gwosc_cw.segments.resolve_analysis_segments", self.result[:2]),
            ("download", "gwosc_cw.sfts.prepare_sfts_from_downloads", self.days),
            ("which", "shutil.which", "/usr/bin/lalpulsar_MakeSFTs"),
        ):
            mock = patch(target, return_value=value)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)

    def prepare(self, source, **kwargs):
        return sfts.prepare_sfts(**{**self.settings, **kwargs}, source=source)

    def test_release_only_delegates_to_release(self):
        result = self.prepare("release", release_url="archive.zip", verbose=False)
        self.assertEqual(result, self.result)
        self.release.assert_called_once_with(**self.settings, release_url="archive.zip")
        self.segments.assert_not_called()
        self.download.assert_not_called()
        self.which.assert_not_called()

    def assert_flags(self, offline):
        self.segments.assert_called_once_with(
            "O3a", "L1", self.start, self.start + 2 * 86400,
            selection=self.settings["selection"],
            cache_dir=self.settings["cache_dir"], offline=offline,
        )

    def test_local_forces_offline_without_executable_or_downloads(self):
        self.which.return_value = None
        self.assertEqual(self.prepare("local", verbose=False), self.result)
        self.assert_flags(offline=True)
        self.download.assert_called_once_with(
            **self.settings, usable_segments=self.usable,
            offline=True, download_missing=False,
        )
        self.release.assert_not_called()
        self.which.assert_not_called()

    def test_frames_passes_identical_selection_and_settings(self):
        self.assertEqual(self.prepare("frames", verbose=False), self.result)
        self.which.assert_called_once_with("lalpulsar_MakeSFTs")
        self.assert_flags(offline=False)
        self.download.assert_called_once_with(
            **self.settings, usable_segments=self.usable,
            offline=False, download_missing=True,
        )
        self.release.assert_not_called()

    def test_frames_can_require_cached_segments(self):
        self.prepare("frames", offline_segments=True, verbose=False)
        self.assert_flags(offline=True)
        self.download.assert_called_once_with(
            **self.settings, usable_segments=self.usable,
            offline=True, download_missing=True,
        )

    def test_missing_executable_fails_before_data_operations(self):
        self.which.return_value = None
        with self.assertRaisesRegex(RuntimeError, "lalpulsar_MakeSFTs"):
            self.prepare("frames", verbose=False)
        self.segments.assert_not_called()
        self.download.assert_not_called()
        self.release.assert_not_called()

    def test_invalid_source_and_missing_release_url(self):
        with self.assertRaisesRegex(ValueError, "Choose release"):
            self.prepare("wrong", verbose=False)
        with self.assertRaisesRegex(ValueError, "release_url"):
            self.prepare("release", verbose=False)
        self.release.assert_not_called()
        self.segments.assert_not_called()
        self.download.assert_not_called()

    def test_default_selection_and_summary(self):
        settings = self.settings.copy()
        del settings["selection"]
        stream = StringIO()
        with redirect_stdout(stream):
            sfts.prepare_sfts(**settings, source="release", release_url="archive.zip")
        self.assertEqual(self.release.call_args.kwargs["selection"], "science")
        self.assertEqual(stream.getvalue(), "Usable time: 0.042 of 2 days\nSFT files: 1\n")

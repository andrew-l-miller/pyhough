"""Optional external MATLAB fixtures; ordinary pytest needs no SFDB data."""
import os
import pytest

from compare_matlab_reference import main


def test_matlab_reference_files():
    peakmap = os.getenv("PYHOUGH_MATLAB_PM")
    houghmap = os.getenv("PYHOUGH_MATLAB_HM")
    if not peakmap and not houghmap:
        pytest.skip("Set PYHOUGH_MATLAB_PM and PYHOUGH_MATLAB_HM to enable real-data regression")
    assert peakmap and houghmap, "Both MATLAB peakmap and Hough map are required"
    args = [peakmap, houghmap]
    for sfdb in os.getenv("PYHOUGH_MATLAB_SFDB", "").split(os.pathsep):
        if sfdb:
            args.extend(["--sfdb-reference", sfdb])
    for fixture in os.getenv("PYHOUGH_MATLAB_INJECTION", "").split(os.pathsep):
        if fixture:
            args.extend(["--injection-reference", fixture])
    if os.getenv("PYHOUGH_MATLAB_REQUIRE_FULL") == "1":
        args.append("--require-full-sfdb")
    assert main(args) == 0

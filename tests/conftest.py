"""Reproducible, headless tests; no detector files or network needed."""

import os

import numpy as np
import pytest

from scientific_summary import summary_calibration, write_summary

os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture
def seeded_numpy():
    """Isolate legacy functions that use the global NumPy RNG."""
    state = np.random.get_state()
    np.random.seed(1729)
    try:
        yield
    finally:
        np.random.set_state(state)


def pytest_addoption(parser):
    parser.addoption(
        "--scientific-report",
        action="store_true",
        help="Show each test name, per-file counts, and measured scientific diagnostics.",
    )


def pytest_configure(config):
    if config.getoption("--scientific-report"):
        config.option.verbose = max(1, config.option.verbose)


def pytest_collection_finish(session):
    if not session.config.getoption("--scientific-report"):
        return
    from collections import Counter

    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    if terminal is None:
        return
    counts = Counter(item.nodeid.split("::", 1)[0] for item in session.items)
    terminal.write_sep("-", "Collected scientific tests")
    for filename, count in sorted(counts.items()):
        terminal.write_line(f"{count:3d}  {filename}")
    terminal.write_line(f"{sum(counts.values()):3d}  TOTAL (including parameterized cases)")


@pytest.fixture
def scientific_report(request):
    """Return a reporting callback only when the optional report is enabled."""
    if not request.config.getoption("--scientific-report"):
        return None

    def report(*lines):
        for line in lines:
            request.node.user_properties.append(("scientific_report", str(line)))

    return report


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    write_summary(terminalreporter, exitstatus, config)
    if not config.getoption("--scientific-report"):
        return
    terminalreporter.write_sep("=", "Scientific diagnostics")
    for outcome in ("passed", "failed", "skipped", "xfailed", "xpassed"):
        for report in terminalreporter.getreports(outcome):
            if report.when != "call":
                continue
            lines = [
                value for key, value in report.user_properties
                if key == "scientific_report"
            ]
            if lines:
                terminalreporter.write_line(f"\n{report.nodeid} [{outcome.upper()}]")
                for line in lines:
                    terminalreporter.write_line(f"  {line}")

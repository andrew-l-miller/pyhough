"""Reproducible, headless tests; no detector files or network needed."""

import os

import numpy as np
import pytest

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

"""Regression checks for CLI wrappers, without accessing any data files."""

import ast
import inspect
from pathlib import Path
import runpy
import sys

import pytest
from pyhough import gfh


class UnexpectedDataAccess(RuntimeError):
    pass


@pytest.mark.parametrize("module", ["run_cw_injection", "run_tcw_injection"])
def test_injection_module_import_does_not_start_search(monkeypatch, module):
    from create_sfdbs import convert_sciseg_file

    def forbid_data_access(*args, **kwargs):
        raise UnexpectedDataAccess("search started during module import")

    # Prevent any personal file paths or real detector data from being accessed.
    monkeypatch.setattr(convert_sciseg_file, "load_sciseg_file", forbid_data_access)
    monkeypatch.setattr(Path, "glob", forbid_data_access)
    monkeypatch.setattr(sys, "argv", [module])
    ns = runpy.run_module("pyhough." + module, run_name="pyhough._test_runner")
    assert callable(ns["main"])


def test_transient_runner_statistics_call_matches_signature():
    # Static contract test, because both runners currently execute an
    # example at import. Use the actual exported function signature, not
    # hard-coded argument counts; this does not execute the run.
    import pyhough

    path = Path(pyhough.__file__).parent / "run_tcw_injection.py"
    tree = ast.parse(path.read_text())
    name = "vary_p0_hfdf_compute_mu_sigma_nonuni_grids"
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
    ]
    assert calls, "Update the regression test if the statistics API is replaced"
    for call in calls:
        signature = inspect.signature(getattr(gfh, name))
        signature.bind(
            *[object() for _ in call.args], **{kw.arg: object() for kw in call.keywords}
        )

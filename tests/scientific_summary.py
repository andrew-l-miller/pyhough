"""Compact terminal and JSON report from the current pytest run only."""
import json
import re
from pathlib import Path
import pytest


@pytest.fixture
def summary_calibration(request):
    def record(model, expected_count, count, expected_cr, cr,
               expected_variance=None, variance=None, distribution="Not specified", gof=None):
        values = (expected_count, count, expected_cr, cr, expected_variance, variance)
        request.node.user_properties.append(("summary_calibration", [model, distribution] + [
            None if v is None else float(v) for v in values] + [gof]))
    return record


def write_summary(terminal, exitstatus, config):
    recovery, calibration, distributions = [], [], []
    outcomes = {}
    for outcome in ("passed", "failed", "error", "skipped", "xfailed", "xpassed"):
        reports = terminal.getreports(outcome)
        outcomes[outcome] = len(reports)
        for report in reports:
            if report.when != "call":
                continue
            name = report.nodeid.split("::")[-1]
            status = outcome.upper()
            for key, value in report.user_properties:
                if key == "summary_calibration":
                    model, distribution, nc, n, ec, c, ev, v, gof = value
                    calibration.append(dict(test=name, model=model, distribution=distribution, expected_count=nc,
                        count=n, expected_cr=ec, cr=c, expected_variance=ev,
                        variance=v, gof=gof, status=status))
                if key != "pipeline_note":
                    continue
                label, lines = value
                text = "\n".join(lines)
                number = r"([-+0-9.eE]+)"
                match = re.search(r"CR="+number+r"(?: \([^)]*\))? \| distance="+number, text)
                if match:
                    h = re.search(r"h0="+number, text)
                    t = re.search(r"TFFT="+number, text)
                    miss = bool(re.search(r"^MISS", text, re.M))
                    recovery.append(dict(test=name, label=label, h0=float(h[1]) if h else None,
                        tfft=float(t[1]) if t else None, cr=float(match[1]),
                        distance=float(match[2]), recovered=not miss, status=status,
                        physical_prediction="not evaluated"))
                match = re.search(r"(?:Power mean|CR mean|standardized mean)="+number+
                    r", std="+number+r", KS(?: distance)?="+number, text)
                if match:
                    distributions.append(dict(test=name, label=label,
                        distribution=("Exp(1), approximate" if "Power mean=" in text and "median" in label.lower() else "Exp(1)") if "Power mean=" in text else "N(0,1), approximate",
                        mean=float(match[1]), std=float(match[2]), ks=float(match[3]), status=status))
    def fmt(v):
        return "--" if v is None else f"{v:.4g}"
    def delta(a,b):
        if a is None or b is None: return "--"
        return f"{100*(b-a)/a:+.2f}%" if a else f"{b-a:+.3g} abs"
    def table(title, headers, rows):
        terminal.write_sep("-", title)
        if not rows:
            terminal.write_line("Not evaluated in this run", yellow=True)
            return
        widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
        def line(row): return " | ".join(str(x).ljust(w) for x,w in zip(row,widths))
        terminal.write_line(line(headers), bold=True)
        for row in rows:
            status = row[-1]
            terminal.write_line(line(row), green=status=="PASSED", red=status in ("FAILED","ERROR","MISS"),
                                yellow=status not in ("PASSED","FAILED","ERROR","MISS"))
    terminal.write_sep("=", "PyHough scientific summary")
    terminal.write_line(" | ".join(f"{k}: {v}" for k,v in outcomes.items()) + f" | exit: {exitstatus}",
                        green=exitstatus==0, red=exitstatus!=0)
    table("Signal recovery (physical prediction not evaluated)",
          ["Test / injection", "h0", "TFFT", "CR", "Distance", "Status"],
          [[r["test"]+" / "+r["label"],fmt(r["h0"]),fmt(r["tfft"]),fmt(r["cr"]),fmt(r["distance"]),
            r["status"] if r["recovered"] or r["status"]!="PASSED" else "EXPECTED MISS" if r["label"]=="Before heterodyning" else "MISS"] for r in recovery])
    table("Independent count / CR calibration", ["Test / model", "Expected PDF / PMF", "Statistic", "Predicted", "Measured", "Difference", "Status"],
          [[r["test"]+" / "+r["model"], ("Standardized " if label=="CR" else "")+r["distribution"], label, fmt(r[a]),fmt(r[b]),delta(r[a],r[b]),r["status"]]
           for r in calibration for label,a,b in [("Count","expected_count","count"),("CR","expected_cr","cr"),("Variance","expected_variance","variance")] if r[a] is not None])
    table("Noise distributions", ["Configuration", "Expected", "Mean", "Std", "KS", "Status"],
          [[r["label"],r["distribution"],fmt(r["mean"]),fmt(r["std"]),fmt(r["ks"]),r["status"]] for r in distributions])
    table("Count PMF goodness of fit (discrete KS, Monte Carlo p)",
          ["Test", "Expected PMF", "N ref", "N obs", "KS", "p", "alpha", "Status"],
          [[r["test"], r["distribution"], g["reference_trials"], g["validation_trials"],
            fmt(g["distance"]), fmt(g["pvalue"]), fmt(g["alpha"]),
            "PASSED" if g["passed"] else "FAILED"]
           for r in calibration if r["gof"] is not None for g in [r["gof"]]])
    terminal.write_line("PMF p-values conditional on fitted independent reference probabilities; CR is an affine transform of counts.")
    terminal.write_line("Physical amplitude-to-CR predictions for full injections and 1% map FAP: not evaluated.", yellow=True)
    path = Path(config.rootpath)/"pytest_scientific_summary.json"
    try:
        path.write_text(json.dumps(dict(exitstatus=int(exitstatus), outcomes=outcomes,
            recovery=recovery, calibration=calibration, distributions=distributions), indent=2)+"\n")
        terminal.write_line(f"JSON report: {path}")
    except OSError as exc:
        terminal.write_line(f"Could not write JSON report: {exc}", yellow=True)

"""Minimal colored summary; only measurements that matter to the search."""
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_sep("=", "Pipeline recovery and noise checks", bold=True)
    for outcome in ("passed", "failed"):
        for report in terminalreporter.getreports(outcome):
            if report.when != "call":
                continue
            for key,value in report.user_properties:
                if key != "pipeline_note":
                    continue
                label,lines=value
                terminalreporter.write_line(f"{outcome.upper()} | {label}",
                    bold=True, green=outcome=="passed", red=outcome=="failed")
                for line in lines:
                    terminalreporter.write_line("  "+line,
                        cyan=line.startswith("INJECT"), bold=line.startswith("CR="),
                        green=line.startswith("CR=") and outcome=="passed",
                        red=line.startswith("CR=") and outcome=="failed")

    rows = [value for outcome in ("passed", "failed")
            for report in terminalreporter.getreports(outcome) if report.when == "call"
            for key, value in report.user_properties if key == "physical_prediction"]
    if rows:
        import json
        from pathlib import Path
        terminalreporter.write_sep("=", "Single-injection count / CR diagnostics (fixed truth template)")
        terminalreporter.write_line("Case        Ninj   Pred count  Obs count   Count SD   Pred CR    Obs CR     CR SD      z*      Vote check", bold=True)
        for r in rows:
            terminalreporter.write_line(
                f"{r['case']:11s} {r['trials']:5d} {r['expected_count']:11.3f} {r['measured_count']:10.3f} "
                f"{r['count_sd']:10.3f} {r['expected_cr']:10.3f} {r['measured_cr']:10.3f} "
                f"{r['cr_sd']:10.3f} {r['predictive_z']:7.3f}   {'PASSED' if r['passed'] else 'FAILED'}",
                green=r['passed'], red=not r['passed'])
        terminalreporter.write_line("* Approximate z only: PSD estimator and correlations not modeled; status checks direct votes.")
        path = Path(config.rootpath)/"pytest_physical_predictions.json"
        path.write_text(json.dumps(rows, indent=2)+"\n")
        terminalreporter.write_line(f"Physical prediction JSON: {path}")

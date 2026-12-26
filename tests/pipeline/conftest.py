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

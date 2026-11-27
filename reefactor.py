"""A beginner-friendly command center for the Reefactor project.

Examples:
    python reefactor.py doctor
    python reefactor.py test
    python reefactor.py plan
    python reefactor.py collect
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run(command, label):
    print(f"\n== {label} ==")
    print("Command:", " ".join(command))
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode:
        raise RuntimeError(f"{label} failed with exit code {completed.returncode}")
    return completed.returncode


def doctor():
    print("Reefactor environment check")
    print("Python:", sys.version.split()[0])
    print("Python executable:", sys.executable)
    print("Project root:", ROOT)
    checks = {
        "config": ROOT / "configs" / "research.yaml",
        "GBR config": ROOT / "configs" / "gbr_study.yaml",
        "tests": ROOT / "tests",
        "research code": ROOT / "src" / "reef",
    }
    for name, path in checks.items():
        print(f"{name}: {'FOUND' if path.exists() else 'MISSING'}")
    return 0


def setup():
    return run([sys.executable, "-m", "pip", "install", "-r", "requirements-research.lock"],
               "Install the pinned research environment")


def test_suite():
    return run([sys.executable, "-m", "pytest", "tests", "-q"], "Run all tests")


def plan(profile=None, common_window=True):
    command = [sys.executable, "run_research.py", "plan", "--config", "configs/gbr_study.yaml"]
    if profile:
        command.extend(["--profile", profile])
    if common_window:
        command.append("--common-window")
    return run(command, "Build an offline data plan")


def catalog():
    return run([sys.executable, "run_research.py", "catalog"], "Print the source catalog")


def survey(profile=None):
    command = [sys.executable, "run_research.py", "survey-design",
               "--config", "configs/gbr_study.yaml"]
    if profile:
        command.extend(["--profile", profile])
    return run(command, "Audit the observational study design")


def next_stage():
    print("Current stage:")
    print("- Research code and offline plans are implemented.")
    print("- 34 local tests pass.")
    print("- No real environmental run or CoralWatch table is currently checked in.")
    print("")
    print("Next stage:")
    print("1. Fetch a small real environmental run.")
    print("2. Fetch and hash the CoralWatch real survey export.")
    print("3. Run survey-design and verify the blocked, lead-safe cohort.")
    print("4. Compare thermal, ocean, wave and meteorology baselines.")
    print("5. Report only measured held-out skill or explicitly report no result.")


def collect():
    RESULTS.mkdir(exist_ok=True)
    record = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "status": "RUNNING",
        "commands": [],
    }
    try:
        for label, command in [
            ("doctor", [sys.executable, "reefactor.py", "doctor"]),
            ("tests", [sys.executable, "-m", "pytest", "tests", "-q"]),
            ("catalog", [sys.executable, "run_research.py", "catalog"]),
            ("long-plan", [sys.executable, "run_research.py", "plan",
                           "--config", "configs/gbr_study.yaml", "--profile",
                           "gbr_wave_long", "--common-window"]),
            ("rich-plan", [sys.executable, "run_research.py", "plan",
                           "--config", "configs/gbr_study.yaml", "--profile",
                           "gbr_all_daily", "--common-window"]),
        ]:
            completed = subprocess.run(command, cwd=ROOT, text=True,
                                       capture_output=True)
            record["commands"].append({
                "label": label,
                "exit_code": completed.returncode,
                "stdout": completed.stdout[-20_000:],
                "stderr": completed.stderr[-20_000:],
            })
            if completed.returncode:
                record["status"] = "PARTIAL_FAILURE"
        if all(item["exit_code"] == 0 for item in record["commands"]):
            record["status"] = "SUCCESS"
    except Exception as exc:
        record["status"] = "PARTIAL_FAILURE"
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    latest = RESULTS / "latest.json"
    dated = RESULTS / f"run-{stamp}.json"
    latest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    dated.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved result record: {latest}")
    print(f"Saved dated copy: {dated}")
    return 0 if record["status"] == "SUCCESS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check the local project and Python setup")
    sub.add_parser("setup", help="Install the pinned research dependencies")
    sub.add_parser("test", help="Run the complete test suite")
    sub.add_parser("catalog", help="List all registered research sources")
    sub.add_parser("plan", help="Build an offline GBR plan; downloads are not allowed")
    sub.add_parser("survey", help="Check the CoralWatch/observer study design")
    sub.add_parser("next", help="Show the current stage and the next research stage")
    sub.add_parser("collect", help="Run safe checks and save a dated result record")
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            code = doctor()
        elif args.command == "setup":
            code = setup()
        elif args.command == "test":
            code = test_suite()
        elif args.command == "catalog":
            code = catalog()
        elif args.command == "plan":
            code = plan("gbr_wave_long")
        elif args.command == "survey":
            code = survey()
        elif args.command == "next":
            next_stage()
            code = 0
        else:
            code = collect()
        return code
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

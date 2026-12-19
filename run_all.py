"""Run the complete study in an environment that is already set up (see setup_and_run.py for the
one-step version that also installs PyTorch and downloads the data).

Usage:  python run_all.py [--skip-2017] [--skip-2018] [--skip-sensitivity] [--quick]
Finished runs with unchanged settings are skipped, so the script can be restarted after an interruption.
"""
import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--skip-2017", action="store_true")
p.add_argument("--skip-2018", action="store_true")
p.add_argument("--skip-sensitivity", action="store_true")
p.add_argument("--skip-selftest", action="store_true")
p.add_argument("--quick", action="store_true", help="short window around the first attack, one seed (smoke run)")
a = p.parse_args()


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "crosspeer", *args], check=True)


if not a.skip_selftest:
    run("selftest")
for name, skip in (("cicids2018", a.skip_2018), ("cicids2017", a.skip_2017)):
    if skip:
        continue
    extra = ["--quick"] if a.quick else []
    run("all", "-c", f"configs/{name}.yaml", "--resume", *extra, *(["--skip-sensitivity"] if a.skip_sensitivity else []))
run("report", "--results", "results")
if Path("manuscript/CrossPeer_Manuscript_Revised.docx").exists():
    run("fill-manuscript", "--template", "manuscript/CrossPeer_Manuscript_Revised.docx",
        "--values", "results/manuscript_values.json", "--results", "results",
        "--out", "manuscript/CrossPeer_Manuscript_Filled.docx")
print("Done. Read results/SUMMARY.md for every table; results/figures holds the figures.")

"""Check status of kernels and pull their OOF outputs into the local oof/ hub.

  python kaggle_run/collect.py --status xgb-s42 lgbm-s42 cat-s42
  python kaggle_run/collect.py --pull   xgb-s42        # download oof/* from the kernel output
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
import tempfile
import shutil
import glob

USER = "szymonkapiski"
PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OOF_DIR = os.path.join(ROOT, "oof")


def kaggle(*args):
    return subprocess.run(
        [PY, "-c", "from kaggle.cli import main; main()", *args],
        capture_output=True, text=True)


def status(slugs):
    for s in slugs:
        r = kaggle("kernels", "status", f"{USER}/{s}")
        line = (r.stdout or r.stderr).strip().replace("\n", " ")
        print(f"  {s:20s} {line}")


def pull(slugs):
    os.makedirs(OOF_DIR, exist_ok=True)
    for s in slugs:
        tmp = tempfile.mkdtemp()
        r = kaggle("kernels", "output", f"{USER}/{s}", "-p", tmp)
        print(f"[pull] {s}: {(r.stdout or r.stderr).strip()[:120]}")
        # kernel writes into oof/ subdir of its output
        found = glob.glob(os.path.join(tmp, "**", "oof_*.npy"), recursive=True) + \
                glob.glob(os.path.join(tmp, "**", "test_*.npy"), recursive=True) + \
                glob.glob(os.path.join(tmp, "**", "_*.json"), recursive=True)
        for f in found:
            shutil.copy(f, os.path.join(OOF_DIR, os.path.basename(f)))
            print(f"   <- {os.path.basename(f)}")
        if not found:
            # also try the kernel log to surface errors
            logs = glob.glob(os.path.join(tmp, "**", "*.log"), recursive=True)
            print(f"   (no oof files found; logs: {logs})")
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", nargs="*", default=None)
    ap.add_argument("--pull", nargs="*", default=None)
    args = ap.parse_args()
    if args.status is not None:
        status(args.status)
    if args.pull is not None:
        pull(args.pull)


if __name__ == "__main__":
    main()

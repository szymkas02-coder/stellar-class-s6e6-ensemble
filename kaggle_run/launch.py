"""Generate + push a Kaggle kernel that runs one model script and emits its OOF.

Each kernel:
  - attaches the competition data + the workspace dataset (our src/+models/ code)
  - copies that code next to the working dir and runs `python -m models.<script> <args>`
  - the model writes oof_*.npy / test_*.npy / _*.json into /kaggle/working/oof

Usage (run with the geo python via the kaggle-cli pattern):
  python kaggle_run/launch.py --slug xgb-s42 --cmd "models.train_xgb --seed 42 --trials 25"
  python kaggle_run/launch.py --slug mlp-s42 --cmd "models.train_mlp --seed 42 --epochs 30" --gpu

After it finishes, collect OOF with kaggle_run/collect.py.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys

USER = "szymonkapiski"
WORKSPACE_DS = "szymonkapiski/stellar-s6e6-workspace"
COMP_DS = "playground-series-s6e6"          # competition data source
PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def kaggle(*args):
    return subprocess.run(
        [PY, "-c", "from kaggle.cli import main; main()", *args],
        capture_output=True, text=True)


ENTRY_TEMPLATE = '''\
# Auto-generated Kaggle kernel entry. Runs one model script from the workspace dataset.
import os, sys, shutil, subprocess, glob

# Find our code in the attached dataset, robust to whatever nesting Kaggle used:
# locate the dir that contains src/config.py and treat its parent as the code root.
def find_code_root():
    for cand in glob.glob("/kaggle/input/**/src/config.py", recursive=True):
        return os.path.dirname(os.path.dirname(cand))   # parent of src/
    raise FileNotFoundError("could not locate src/config.py under /kaggle/input")

CODE_ROOT = find_code_root()
print("CODE_ROOT =", CODE_ROOT, flush=True)
for pkg in ("src", "models"):
    src_path = os.path.join(CODE_ROOT, pkg)
    dst = os.path.join("/kaggle/working", pkg)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    if os.path.exists(src_path):
        shutil.copytree(src_path, dst)

os.makedirs("/kaggle/working/oof", exist_ok=True)
os.chdir("/kaggle/working")
sys.path.insert(0, "/kaggle/working")

PIP = {pip_list!r}
if PIP:
    print("PIP INSTALL:", PIP, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP])

cmd = [sys.executable, "-m"] + {cmd_list!r}
print("RUNNING:", " ".join(cmd), flush=True)
rc = subprocess.run(cmd).returncode
print("EXIT CODE:", rc, flush=True)
sys.exit(rc)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, help="kernel slug (must be unique per concurrent run)")
    ap.add_argument("--cmd", required=True, help="e.g. 'models.train_xgb --seed 42 --trials 25'")
    ap.add_argument("--gpu", action="store_true", help="request a GPU accelerator")
    ap.add_argument("--pip", nargs="*", default=[], help="pip packages to install in the kernel")
    ap.add_argument("--datasets", nargs="*", default=[],
                    help="extra dataset slugs to attach (e.g. szymonkapiski/stellar-s6e6-oof)")
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--no-push", action="store_true",
                    help="generate the kernel folder + metadata but DO NOT push/run it")
    args = ap.parse_args()

    folder = os.path.join(ROOT, "kaggle_run", "kernels", args.slug)
    os.makedirs(folder, exist_ok=True)

    cmd_list = args.cmd.split()
    with open(os.path.join(folder, "entry.py"), "w") as f:
        f.write(ENTRY_TEMPLATE.format(cmd_list=cmd_list, pip_list=args.pip))

    meta = {
        "id": f"{USER}/{args.slug}",
        "title": args.slug,
        "code_file": "entry.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(args.gpu),
        "enable_internet": True,
        "dataset_sources": [WORKSPACE_DS] + list(args.datasets),
        "competition_sources": [COMP_DS],
        "kernel_sources": [],
    }
    if args.gpu:
        # T4 (sm_75) is compatible with Kaggle's pre-installed PyTorch; the default GPU is
        # P100 (sm_60) which that torch build does NOT support -> must pin T4 explicitly.
        meta["machine_shape"] = "NvidiaTeslaT4"
    with open(os.path.join(folder, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if args.no_push:
        print(f"[launch] generated (NOT pushed) {USER}/{args.slug}  gpu={args.gpu} pip={args.pip}")
        return

    push_args = ["kernels", "push", "-p", folder]
    if args.timeout:
        push_args += ["-t", str(args.timeout)]
    r = kaggle(*push_args)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr); sys.exit(1)
    print(f"[launch] pushed {USER}/{args.slug}  (gpu={args.gpu})")


if __name__ == "__main__":
    main()

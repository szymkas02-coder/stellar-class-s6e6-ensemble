"""Fetch + pretty-print Kaggle kernel logs (the `kernels output` JSON is unreadable raw).

Kaggle returns the log as a JSON array of {stream_name, time, data} records. This downloads
each kernel's output and prints the stdout (and optionally stderr) as plain text, so you can
actually read training progress.

Run: python kaggle_run/fetch_logs.py <slug> [<slug> ...]
     python kaggle_run/fetch_logs.py --all          # the standard b3-* + oof-search set
     python kaggle_run/fetch_logs.py b3-cat-rawsky3w --stderr
"""
from __future__ import annotations
import sys, os, json, glob, argparse, subprocess

USER = "szymonkapiski"
PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle_run", "kernels", "_logs")
DEFAULT = ["oof-search", "b3-cat-rawsky3w", "b3-cat-rawsky3", "b3-et-rawsky3w", "b3-mlp-rawsky3w"]


def kaggle(*a):
    return subprocess.run([PY, "-c", "from kaggle.cli import main; main()", *a],
                          capture_output=True, text=True)


def fetch_one(slug, show_stderr=False, tail=None):
    os.makedirs(OUT, exist_ok=True)
    # remove stale
    for p in glob.glob(os.path.join(OUT, f"{slug}.log")):
        os.remove(p)
    st = kaggle("kernels", "status", f"{USER}/{slug}")
    status = "".join(c for c in st.stdout if c).strip().splitlines()[-1] if st.stdout else "?"
    r = kaggle("kernels", "output", f"{USER}/{slug}", "-p", OUT)
    logp = os.path.join(OUT, f"{slug}.log")
    print(f"\n{'='*70}\n{slug}  [{status}]\n{'='*70}", flush=True)
    if not os.path.exists(logp):
        print("  (no log available yet — script kernels expose logs late / on completion)")
        return
    try:
        recs = json.load(open(logp, encoding="utf-8"))
    except Exception as e:
        print(f"  (could not parse log json: {e})"); return
    lines = []
    for rec in recs:
        if rec.get("stream_name") == "stderr" and not show_stderr:
            continue
        lines.append(rec.get("data", "").rstrip("\n"))
    if tail:
        lines = lines[-tail:]
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--stderr", action="store_true")
    ap.add_argument("--tail", type=int, default=None)
    args = ap.parse_args()
    slugs = DEFAULT if args.all or not args.slugs else args.slugs
    for s in slugs:
        fetch_one(s, show_stderr=args.stderr, tail=args.tail)


if __name__ == "__main__":
    main()

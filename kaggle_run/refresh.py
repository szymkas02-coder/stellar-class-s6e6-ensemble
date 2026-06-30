"""One-shot: pull all finished kernels' OOF, print the local leaderboard, run the blend.

  python kaggle_run/refresh.py --pull xgb-s42 lgbm-s42 cat-s42 classical-s42 tabm-s42 mlp-s42
  python kaggle_run/refresh.py                # just leaderboard + blend on whatever OOF is local
"""
from __future__ import annotations
import argparse
import json
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OOF_DIR = os.path.join(ROOT, "oof")


def leaderboard():
    """Rank singles by BALANCED accuracy (the competition metric), computed LIVE from each OOF
    so the table is always on the right metric — old sidecars stored plain accuracy under
    `cv_acc`, weighted-retrain sidecars store balanced accuracy; recomputing avoids mixing them."""
    from sklearn.metrics import balanced_accuracy_score, accuracy_score
    from src.data import load_raw, get_y
    from src.oof import load_oof
    train, _ = load_raw(); y = get_y(train)
    rows = []
    for jf in glob.glob(os.path.join(OOF_DIR, "_*.json")):
        d = json.load(open(jf))
        name = d["name"]
        try:
            p = load_oof(name)[0].argmax(1)
            if len(p) != len(y):
                continue
            bacc = balanced_accuracy_score(y, p)
            acc = accuracy_score(y, p)
        except Exception:
            continue
        rows.append((bacc, name, d.get("family", "?"), acc, d.get("macro_f1")))
    rows.sort(reverse=True)
    print("\n=== LOCAL LEADERBOARD (single-model CV BALANCED accuracy) ===")
    print(f"{'rank':>4}  {'name':24s} {'family':16s} {'BAL-acc':>9} {'plain':>8} {'macroF1':>8}")
    for i, (bacc, name, fam, acc, f1) in enumerate(rows, 1):
        f1s = f"{f1:.4f}" if f1 else "   -  "
        print(f"{i:>4}  {name:24s} {fam:16s} {bacc:>9.5f} {acc:>8.5f} {f1s:>8}")
    return [r[1] for r in rows]


def correlations(names):
    """Print pairwise correlation of models' OOF (flattened prob matrices). High correlation
    (>~0.97) means a model adds little to the blend — diversity is what lifts the ensemble."""
    import numpy as np
    from src.oof import load_oof
    if len(names) < 2:
        return
    vecs = {n: load_oof(n)[0].ravel() for n in names}
    print("\n=== OOF pairwise correlation (lower = more diverse = better for blend) ===")
    print("        " + " ".join(f"{n[:8]:>8}" for n in names))
    for a in names:
        row = " ".join(f"{np.corrcoef(vecs[a], vecs[b])[0,1]:>8.4f}" for b in names)
        print(f"{a[:8]:>8} {row}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", nargs="*", default=None)
    ap.add_argument("--corr", action="store_true", help="also print OOF correlation matrix")
    args = ap.parse_args()

    if args.pull:
        from kaggle_run.collect import pull
        pull(args.pull)

    names = leaderboard()
    if args.corr:
        correlations(names)
    if len(names) >= 1:
        from src.data import load_raw, get_y
        from src.blend import blend, make_submission
        train, _ = load_raw(); y = get_y(train)
        if len(names) == 1:
            print("\n[blend] only one model available — blend == that model; skipping.")
            return
        cv, full, _, _, X_test = blend(names, y)
        make_submission(full, X_test, out_path=os.path.join(ROOT, "subs", "submission.csv"))


if __name__ == "__main__":
    main()

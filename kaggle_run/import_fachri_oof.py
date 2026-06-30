"""Import fachri00/ps6e6-stacker — 43 diverse public OOFs (the richest external pool).

Layout: oof/<name>_oof.csv  +  test_pred/<name>_test.csv, both with columns GALAXY,QSO,STAR,
no id column (train/test order). Each is gated on argmax balanced-acc >= --min-bacc vs our y.

Writes oof_fa_<name>.npy / test_fa_<name>.npy (+ sidecar). Saves only those clearing the gate.

Run: python kaggle_run/import_fachri_oof.py --src <extracted ps6e6-stacker dir>
"""
from __future__ import annotations
import sys, os, argparse, glob, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.config import CLASSES, N_TRAIN, N_TEST
from sklearn.metrics import balanced_accuracy_score, accuracy_score


def load_probs(path, n_expect):
    df = pd.read_csv(path)
    if not all(c in df.columns for c in CLASSES):
        raise ValueError(f"{path}: cols {list(df.columns)} missing {CLASSES}")
    if len(df) > n_expect:            # augmented-train guard (head = comp rows in order)
        df = df.iloc[:n_expect]
    assert len(df) == n_expect, f"{path}: {len(df)} rows != {n_expect}"
    P = df[CLASSES].to_numpy(dtype=np.float32)
    P = np.clip(P, 1e-7, None)
    return P / P.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--min-bacc", type=float, default=0.90)
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    oof_dir = os.path.join(ROOT, "oof"); os.makedirs(oof_dir, exist_ok=True)

    oof_files = sorted(glob.glob(os.path.join(args.src, "oof", "*_oof.csv")))
    print(f"[fachri] {len(oof_files)} OOF csvs")
    summary, rejected = [], []
    for op in oof_files:
        stem = os.path.basename(op)[:-len("_oof.csv")]
        tp = os.path.join(args.src, "test_pred", f"{stem}_test.csv")
        if not os.path.exists(tp):
            print(f"  !! no test file for {stem}; skip"); continue
        try:
            P_oof = load_probs(op, N_TRAIN)
        except Exception as e:
            print(f"  !! {stem}: {e}; skip"); continue
        bacc = balanced_accuracy_score(y, P_oof.argmax(1))
        acc = accuracy_score(y, P_oof.argmax(1))
        if bacc < args.min_bacc:
            print(f"  {stem:34s} bal={bacc:.5f}  REJECT(misaligned?)"); rejected.append(stem); continue
        try:
            P_test = load_probs(tp, N_TEST)
        except Exception as e:
            print(f"  !! {stem}: test {e}; skip"); continue
        name = f"fa_{stem}"
        np.save(os.path.join(oof_dir, f"oof_{name}.npy"), P_oof.astype(np.float32))
        np.save(os.path.join(oof_dir, f"test_{name}.npy"), P_test.astype(np.float32))
        with open(os.path.join(oof_dir, f"_{name}.json"), "w") as f:
            json.dump({"name": name, "source": "fachri00/ps6e6-stacker",
                       "cv_bacc": float(bacc), "cv_acc_plain": float(acc),
                       "family": "external", "features": "external"}, f, indent=2)
        print(f"  {stem:34s} bal={bacc:.5f} plain={acc:.5f}  OK")
        summary.append((name, bacc))

    print(f"\n[fachri] imported {len(summary)} (rejected {len(rejected)}: {rejected})")
    for n, b in sorted(summary, key=lambda x: -x[1]):
        print(f"   {n:40s} bal-acc={b:.5f}")


if __name__ == "__main__":
    main()

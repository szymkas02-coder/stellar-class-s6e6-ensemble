"""Import the 5 MISSING Deotte stacker members (xgb-v0/v1/v3, cat-v0/v3).

These are the 5 OOF members in his `gpu-logistic-regression-stacker` STACKING_FILES that
we did NOT already have via dt_/fa_ (cross-ref 2026-06-28). They are his own GBDTs from a
~370-col balanced-TE pipeline => decorrelated-and-strong members our saturated pool lacks.
They explain his +0.0009 over us (pool composition, not the stacker recipe).

Layouts (already downloaded with `kaggle kernels output cdeotte/<nb>`):
  xgb0: csv `prob_GALAXY/QSO/STAR` (oof has 677347 rows = 577347 + 100000 extra -> slice HEAD N_TRAIN)
  xgb1: npy (N,3) clean
  xgb3: npy (N,3) clean
  cat0: csv with `id` + prob cols
  cat3: npy (N,3) clean

Gate: argmax balanced-acc vs our y must be >= 0.90 (misaligned scores ~0.33).
Writes oof_dt_<name>.npy / test_dt_<name>.npy + sidecar with prefix dt_.

Run: python kaggle_run/import_deotte5.py --base <TEMP>/deotte5
"""
from __future__ import annotations
import sys, os, argparse, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.config import CLASSES, N_TRAIN, N_TEST
from sklearn.metrics import balanced_accuracy_score, accuracy_score

PROB_COLS = [f"prob_{c}" for c in CLASSES]  # prob_GALAXY, prob_QSO, prob_STAR

# member -> (kernel dir, oof file, test file)
MEMBERS = {
    "xgb0": ("xgb-v0-for-s6e6", "oof_xgb_cv.csv", "test_xgb_preds.csv"),
    "xgb1": ("xgb-v1-for-s6e6", "oof_preds.npy", "test_preds.npy"),
    "xgb3": ("xgb-v3-for-s6e6", "stellar_class_xgb_oof_preds_raw.npy", "stellar_class_xgb_test_preds_raw.npy"),
    "cat0": ("cat-v0-for-s6e6", "catboost_oof_predictions.csv", "catboost_test_predictions.csv"),
    "cat3": ("cat-v3-for-s6e6", "train_oof/cat-3_oof.npy", "test_preds/cat-3_test_preds.npy"),
}


def load_probs(path, n_expect):
    if path.endswith(".npy"):
        P = np.load(path).astype(np.float32)
    else:
        df = pd.read_csv(path)
        if "id" in df.columns:
            df = df.sort_values("id").reset_index(drop=True)
        P = df[PROB_COLS].to_numpy(dtype=np.float32)
    # some OOFs carry EXTRA rows appended after the comp rows -> take the HEAD n_expect.
    if len(P) > n_expect:
        P = P[:n_expect]
    assert len(P) == n_expect, f"{path}: {len(P)} rows != {n_expect}"
    P = np.clip(P, 1e-7, None)
    P = P / P.sum(1, keepdims=True)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir holding the 5 downloaded kernel-output subdirs")
    ap.add_argument("--min-bacc", type=float, default=0.90)
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    oof_dir = os.path.join(ROOT, "oof"); os.makedirs(oof_dir, exist_ok=True)

    summary = []
    for short, (d, of, tf) in MEMBERS.items():
        op = os.path.join(args.base, d, of)
        tp = os.path.join(args.base, d, tf)
        P_oof = load_probs(op, N_TRAIN)
        bacc = balanced_accuracy_score(y, P_oof.argmax(1))
        acc = accuracy_score(y, P_oof.argmax(1))
        ok = bacc >= args.min_bacc
        print(f"  {short:6s} OOF bal-acc={bacc:.5f} plain={acc:.5f}  {'OK' if ok else 'REJECT(misaligned?)'}")
        if not ok:
            continue
        P_test = load_probs(tp, N_TEST)
        name = f"dt_{short}"
        np.save(os.path.join(oof_dir, f"oof_{name}.npy"), P_oof.astype(np.float32))
        np.save(os.path.join(oof_dir, f"test_{name}.npy"), P_test.astype(np.float32))
        with open(os.path.join(oof_dir, f"_{name}.json"), "w") as f:
            json.dump({"name": name, "source": f"cdeotte/{d}",
                       "cv_bacc": float(bacc), "cv_acc_plain": float(acc),
                       "family": "deotte_external", "features": "deotte_370col"}, f, indent=2)
        summary.append((name, bacc))

    print("\n[import] imported (passed alignment gate):")
    for n, b in sorted(summary, key=lambda x: -x[1]):
        print(f"   {n:10s} bal-acc={b:.5f}")


if __name__ == "__main__":
    main()

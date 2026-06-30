"""Import Chris Deotte's PUBLIC S6E6 OOF + test predictions as blendable members.

Source: kaggle dataset `cdeotte/s6e6-oof-and-test-preds` (his 6 strong models:
xgb6, lgbm5, tabm0, tabm1, realmlp0, realmlp2). These are ~0.968 BALANCED-acc models —
~0.009 stronger than our best single AND from a different feature pipeline (his ~370-col
balanced-TE set), so they are the decorrelated-AND-strong members our saturated blend needs.

ALIGNMENT (the gate): his OOF rows must map to OUR train.csv order (id 0..N-1).
  - files WITH an `id` column: sort by id, reindex to 0..N-1.
  - files WITHOUT id (xgb6, tabm1): assume row order == train order; VERIFY by balanced-acc
    of argmax vs true y (a real OOF must score ~0.96; a misaligned one scores ~chance 0.33).
Test files map to test.csv order (id 0..M-1) the same way.

Writes oof_dt_<name>.npy / test_dt_<name>.npy (+ sidecar) into oof/ so they join the pool.
The `dt_` prefix marks them as Deotte's (external), distinct from our own models.

Run: python kaggle_run/import_deotte_oof.py --src <dir with the downloaded csvs>
"""
from __future__ import annotations
import sys, os, argparse, glob, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.config import CLASSES, N_TRAIN, N_TEST
from sklearn.metrics import balanced_accuracy_score, accuracy_score

# his file stem -> our short member name
NAME_MAP = {
    "xgb6_v1": "xgb6", "lgbm5_v1": "lgbm5", "tabm0_v2": "tabm0",
    "tabm1_v1": "tabm1", "realmlp0_v12": "realmlp0", "realmlp2_v10": "realmlp2",
}


def _stem(path):
    b = os.path.basename(path)
    # oof_final_xgb6_v1.csv / oof_preds_lgbm5_v1.csv -> xgb6_v1 / lgbm5_v1
    b = b.replace("oof_", "").replace("test_", "").replace("final_", "").replace("preds_", "")
    return b[:-4]  # strip .csv


def load_probs(path, n_expect):
    df = pd.read_csv(path)
    # tabm0 is saved FLATTENED: one column, 3*n_expect rows = [G,Q,S, G,Q,S, ...] per sample.
    if df.shape[1] == 1 and len(df) == 3 * n_expect:
        P = df.iloc[:, 0].to_numpy(dtype=np.float32).reshape(n_expect, 3)
        P = np.clip(P, 1e-7, None); P = P / P.sum(1, keepdims=True)
        return P
    if "id" in df.columns:
        df = df.sort_values("id").reset_index(drop=True)
        ids = df["id"].to_numpy()
        # ids must be a CONTIGUOUS block of length n_expect (Deotte offsets test ids by N_TRAIN,
        # so test ids are 577347..824781 — accept any contiguous run, just check the span).
        assert len(ids) == n_expect and (ids.max() - ids.min()) == n_expect - 1, \
            f"{path}: id span {ids.min()}..{ids.max()} n={len(ids)} not a contiguous block of {n_expect}"
        df = df[CLASSES]
    else:
        assert len(df) == n_expect, f"{path}: {len(df)} rows != {n_expect} (no id col to realign)"
        df = df[CLASSES]
    P = df.to_numpy(dtype=np.float32)
    # renormalise defensively (some are logits-ish / rounding)
    P = np.clip(P, 1e-7, None)
    P = P / P.sum(1, keepdims=True)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir with Deotte's downloaded csvs")
    ap.add_argument("--min-bacc", type=float, default=0.90,
                    help="reject an OOF whose argmax balanced-acc vs y is below this (alignment gate)")
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    oof_dir = os.path.join(ROOT, "oof"); os.makedirs(oof_dir, exist_ok=True)

    oof_files = sorted(glob.glob(os.path.join(args.src, "oof_*.csv")))
    print(f"[import] {len(oof_files)} OOF csvs in {args.src}")
    summary = []
    for op in oof_files:
        stem = _stem(op)
        short = NAME_MAP.get(stem, stem)
        # matching test file: same stem, oof_->test_
        tp_candidates = glob.glob(os.path.join(args.src, f"test_*{stem}.csv"))
        if not tp_candidates:
            print(f"  !! no test file for {stem}; skip"); continue
        tp = tp_candidates[0]

        P_oof = load_probs(op, N_TRAIN)
        bacc = balanced_accuracy_score(y, P_oof.argmax(1))
        acc = accuracy_score(y, P_oof.argmax(1))
        ok = bacc >= args.min_bacc
        flag = "OK " if ok else "REJECT(misaligned?)"
        print(f"  {short:10s} OOF bal-acc={bacc:.5f} plain={acc:.5f}  {flag}")
        if not ok:
            continue
        P_test = load_probs(tp, N_TEST)

        name = f"dt_{short}"
        np.save(os.path.join(oof_dir, f"oof_{name}.npy"), P_oof.astype(np.float32))
        np.save(os.path.join(oof_dir, f"test_{name}.npy"), P_test.astype(np.float32))
        with open(os.path.join(oof_dir, f"_{name}.json"), "w") as f:
            json.dump({"name": name, "source": "cdeotte/s6e6-oof-and-test-preds",
                       "cv_bacc": float(bacc), "cv_acc_plain": float(acc),
                       "family": "deotte_external", "features": "deotte_370col"}, f, indent=2)
        summary.append((name, bacc))

    print("\n[import] imported (passed alignment gate):")
    for n, b in sorted(summary, key=lambda x: -x[1]):
        print(f"   {n:14s} bal-acc={b:.5f}")


if __name__ == "__main__":
    main()

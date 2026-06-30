"""Import a public OOF dataset that's ALREADY in (N,3) .npy form (e.g. lzsecurity).

Generalises import_deotte_oof.py for the case where files are saved as
  oof_<name>.npy  (577347, 3)  +  test_<name>.npy  (247435, 3)
with the GALAXY,QSO,STAR column order (= ours). Same alignment gate: argmax
balanced-acc vs our y must clear --min-bacc (a misaligned OOF scores ~chance 0.33).

Writes oof_<prefix><name>.npy / test_<prefix><name>.npy (+ sidecar) into oof/.

Run: python kaggle_run/import_npy_oof.py --src <dir> --prefix ext_ --source <slug>
"""
from __future__ import annotations
import sys, os, argparse, glob, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.config import N_TRAIN, N_TEST
from sklearn.metrics import balanced_accuracy_score, accuracy_score


def _norm(P):
    P = np.asarray(P, dtype=np.float32)
    if P.ndim == 1 and P.size % 3 == 0:          # flattened [G,Q,S,...] guard
        P = P.reshape(-1, 3)
    P = np.clip(P, 1e-7, None)
    return P / P.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--prefix", default="ext_")
    ap.add_argument("--source", default="external")
    ap.add_argument("--min-bacc", type=float, default=0.90)
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    oof_dir = os.path.join(ROOT, "oof"); os.makedirs(oof_dir, exist_ok=True)

    oof_files = sorted(glob.glob(os.path.join(args.src, "oof_*.npy")))
    print(f"[import-npy] {len(oof_files)} OOF npy in {args.src}")
    summary = []
    for op in oof_files:
        stem = os.path.basename(op)[len("oof_"):-len(".npy")]
        tp = os.path.join(args.src, f"test_{stem}.npy")
        if not os.path.exists(tp):
            print(f"  !! no test file for {stem}; skip"); continue

        P_oof = _norm(np.load(op))
        # Some publishers AUGMENT train with the original SDSS data (extra rows appended AFTER
        # our 577347). The competition train rows sit FIRST, in order — slice the head and verify
        # via the alignment gate (a wrong slice scores ~chance).
        if P_oof.shape[0] > N_TRAIN and P_oof.shape[1] == 3:
            print(f"  .. {stem}: oof has {P_oof.shape[0]} rows (>{N_TRAIN}); using HEAD {N_TRAIN} (augmented-train guess)")
            P_oof = P_oof[:N_TRAIN]
        if P_oof.shape != (N_TRAIN, 3):
            print(f"  !! {stem}: oof shape {P_oof.shape} != ({N_TRAIN},3); skip"); continue
        bacc = balanced_accuracy_score(y, P_oof.argmax(1))
        acc = accuracy_score(y, P_oof.argmax(1))
        ok = bacc >= args.min_bacc
        print(f"  {stem:16s} OOF bal-acc={bacc:.5f} plain={acc:.5f}  {'OK ' if ok else 'REJECT(misaligned?)'}")
        if not ok:
            continue

        P_test = _norm(np.load(tp))
        if P_test.shape != (N_TEST, 3):
            print(f"  !! {stem}: test shape {P_test.shape} != ({N_TEST},3); skip"); continue

        name = f"{args.prefix}{stem}"
        np.save(os.path.join(oof_dir, f"oof_{name}.npy"), P_oof.astype(np.float32))
        np.save(os.path.join(oof_dir, f"test_{name}.npy"), P_test.astype(np.float32))
        with open(os.path.join(oof_dir, f"_{name}.json"), "w") as f:
            json.dump({"name": name, "source": args.source,
                       "cv_bacc": float(bacc), "cv_acc_plain": float(acc),
                       "family": "external", "features": "external"}, f, indent=2)
        summary.append((name, bacc))

    print("\n[import-npy] imported (passed alignment gate):")
    for n, b in sorted(summary, key=lambda x: -x[1]):
        print(f"   {n:18s} bal-acc={b:.5f}")


if __name__ == "__main__":
    main()

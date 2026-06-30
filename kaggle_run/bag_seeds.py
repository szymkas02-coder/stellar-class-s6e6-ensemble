"""Average several seed-OOFs of the SAME model into a single bagged OOF (variance reduction).

  python kaggle_run/bag_seeds.py --base lgbm_rawsky --seeds 42 1 2 --out lgbm_rawsky_bag

Reads oof_<base>_s<seed>.npy + test_<base>_s<seed>.npy for each seed, averages them (probabilities,
row-aligned — same frozen folds so OOF rows correspond), recomputes the honest CV acc on the averaged
OOF, and saves oof_<out>.npy / test_<out>.npy / _<out>.json. This is level-1 seed-bagging (allowed):
a lower-variance version of the same anchor, which lifts the blend floor without changing the recipe.
"""
import sys, os, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from src.data import load_raw, get_y
from src.oof import load_oof, save_oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="model base name, e.g. lgbm_rawsky")
    ap.add_argument("--seeds", nargs="+", type=int, required=True, help="seeds to average")
    ap.add_argument("--out", required=True, help="output OOF name, e.g. lgbm_rawsky_bag")
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    members = [f"{args.base}_s{s}" for s in args.seeds]
    oofs, tests, solo = [], [], []
    for m in members:
        o, t = load_oof(m)
        oofs.append(o); tests.append(t)
        solo.append(balanced_accuracy_score(y, o.argmax(1)))   # metric = BALANCED accuracy
        print(f"[bag] {m}: solo BAL-CV={solo[-1]:.5f}", flush=True)

    oof_avg = np.mean(oofs, axis=0)
    test_avg = np.mean(tests, axis=0)
    cv = balanced_accuracy_score(y, oof_avg.argmax(1))          # headline = balanced acc
    cv_plain = accuracy_score(y, oof_avg.argmax(1))             # secondary diagnostic
    f1 = f1_score(y, oof_avg.argmax(1), average="macro")
    print(f"[bag] {args.out} = mean of {len(members)} seeds -> BAL-CV={cv:.5f}  "
          f"(plain={cv_plain:.5f}  macroF1={f1:.4f}; best solo {max(solo):.5f}; "
          f"bag lift {cv-max(solo):+.5f})", flush=True)

    save_oof(args.out, oof_avg, test_avg, y, cv_acc=cv,
             meta={"family": "lightgbm", "features": "raw_sky", "macro_f1": f1,
                   "cv_bacc": cv, "cv_acc_plain": cv_plain,
                   "bag_of": members, "note": "seed-bag average"})


if __name__ == "__main__":
    main()

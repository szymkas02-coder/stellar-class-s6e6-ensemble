"""Replicate Deotte's GPU-LR stacker recipe on OUR 135-OOF pool, and A/B it vs our blender.

His recipe (from gpu-logistic-regression-stacker, Version 9):
  - input transform: per-class LOGIT  log(p/(1-p)) clipped to +-30   (we used log(p))
  - 5-SEED BAG: seeds 42..46, each its own 5-fold StratifiedKFold, OOF + test AVERAGED
  - multinomial logreg, strong-ish L2 (C=0.1), class_weight='balanced' per fold
  - STACK ALL strong members (no hard forward/backward selection)

This runs on CPU (sklearn lbfgs == his Adam optimum; both solve the same L2 multinomial logreg).
We TEST his levers one at a time so we know WHICH one closes the gap, not just "his is better".

Run:  python -m src.deotte_stacker            (writes submission.csv on the winning config)
      python -m src.deotte_stacker --pool all  (use every OOF in the pool, his 'stack all')
"""
from __future__ import annotations
import sys, os, argparse, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.oof import load_oof, list_oof_names
from src.config import N_CLASSES, CLASSES, CV_SEED, SAMPLE_SUB_CSV

OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else ROOT
EPS = 1e-15
LOGIT_CLIP = 30.0

# The shipped lean-18 (our current best, balanced-CV 0.97011 / LB 0.97021).
SHIP18 = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
          'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
          'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
          'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42']


def t_logprob(p):
    return np.log(np.clip(p, 1e-6, 1.0))

def t_logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.clip(np.log(p / (1 - p)), -LOGIT_CLIP, LOGIT_CLIP)


def stack(names, which, tf):
    return np.hstack([tf(load_oof(n)[0 if which == "oof" else 1]) for n in names]).astype(np.float32)


def stacker_cv(names, y, transform, C=0.1, n_seeds=1, seed0=CV_SEED, return_test=False):
    """Deotte-style stacker. n_seeds>1 => bag seeds [seed0..seed0+n_seeds) each with its OWN
    StratifiedKFold(random_state=seed) and AVERAGE the OOF (and test) probs. Returns balanced CV
    (and optionally the averaged full-train-refit test prediction matrix)."""
    Xo = stack(names, "oof", transform)
    Xt = stack(names, "test", transform) if return_test else None
    N = len(y)
    oof_sum = np.zeros((N, N_CLASSES), dtype=np.float64)
    test_sum = np.zeros((len(Xt), N_CLASSES), dtype=np.float64) if return_test else None
    for s in range(seed0, seed0 + n_seeds):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        oof = np.zeros((N, N_CLASSES))
        for tr, va in skf.split(np.zeros(N), y):
            clf = LogisticRegression(C=C, max_iter=1000, n_jobs=1, solver="lbfgs",
                                     random_state=CV_SEED, class_weight="balanced")
            clf.fit(Xo[tr], y[tr])
            oof[va] = clf.predict_proba(Xo[va])
        oof_sum += oof
        if return_test:
            full = LogisticRegression(C=C, max_iter=1000, n_jobs=1, solver="lbfgs",
                                      random_state=CV_SEED, class_weight="balanced").fit(Xo, y)
            test_sum += full.predict_proba(Xt)
    oof_avg = oof_sum / n_seeds
    bacc = balanced_accuracy_score(y, oof_avg.argmax(1))
    if return_test:
        return bacc, (test_sum / n_seeds)
    return bacc


def _strong_pool(min_cv):
    """All members whose single-model balanced CV (from _<name>.json sidecar 'cv_acc') >= min_cv.
    His 'stack all STRONG' middle ground between the lean 18 and the full pool. Members without a
    readable sidecar (e.g. some externals) are KEPT (we can't judge them, don't silently drop)."""
    import glob
    from src.config import OOF_INPUT_DIRS
    keep = []
    for name in list_oof_names():
        cv = None
        for d in OOF_INPUT_DIRS:
            p = os.path.join(d, f"_{name}.json")
            if os.path.exists(p):
                try:
                    cv = json.load(open(p)).get("cv_acc")
                except Exception:
                    cv = None
                break
        if cv is None or cv >= min_cv:
            keep.append(name)
    return sorted(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="ship18", help="ship18 | all | strong  (which member set)")
    ap.add_argument("--min-cv", type=float, default=0.965,
                    help="for --pool strong: keep members with single balanced-CV >= this")
    ap.add_argument("--write-sub", action="store_true", help="write submission.csv on the best config")
    ap.add_argument("--c-sweep", action="store_true",
                    help="instead of the 4-lever ablation, sweep C over a wide range with LOGIT + "
                         "5-seed-bag locked in (isolates the L2 strength, which the ablation under-samples)")
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    have = set(list_oof_names())
    if args.pool == "ship18":
        members = SHIP18
    elif args.pool == "strong":
        members = _strong_pool(args.min_cv)
    else:  # all
        members = sorted(have)
    members = [m for m in members if m in have]
    print(f"[stacker] pool='{args.pool}'  {len(members)} members", flush=True)

    if args.c_sweep:
        # Logit + 1-seed (fast) to RANK C; the winner is re-validated with 5-seed below.
        print("\n=== C-SWEEP (logit transform, 1-seed for ranking) ===", flush=True)
        Cs = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0]
        scored = {}
        for C in Cs:
            scored[C] = stacker_cv(members, y, t_logit, C=C, n_seeds=1)
            print(f"  C={C:<5} logit 1seed  BAC={scored[C]:.5f}", flush=True)
        bestC = max(scored, key=scored.get)
        print(f"\n[stacker] best C={bestC} (1seed BAC={scored[bestC]:.5f}); re-validating with 5-seed bag...", flush=True)
        if args.write_sub:
            bacc, test_pred = stacker_cv(members, y, t_logit, C=bestC, n_seeds=5, return_test=True)
            sub = pd.read_csv(SAMPLE_SUB_CSV)
            sub["class"] = [CLASSES[i] for i in test_pred.argmax(1)]
            out = os.path.join(OUT_DIR, "submission.csv")
            sub.to_csv(out, index=False)
            print(f"[stacker] wrote {out}  (logit C={bestC} 5seed, BAC={bacc:.5f})", flush=True)
            json.dump({"pool": args.pool, "members": members, "bacc": float(bacc),
                       "config": f"logit C={bestC} 5seed (c-sweep winner)"},
                      open(os.path.join(OUT_DIR, "stacker_info.json"), "w"), indent=2)
        return

    # ----- The ablation: isolate WHICH of Deotte's levers helps -----
    print("\n=== ABLATION (each lever vs our baseline) ===", flush=True)
    results = {}
    results["A_ours  log(p) C=0.3 1seed"] = stacker_cv(members, y, t_logprob, C=0.3, n_seeds=1)
    results["B_logit       C=0.3 1seed"] = stacker_cv(members, y, t_logit,  C=0.3, n_seeds=1)
    results["C_logit       C=0.1 1seed"] = stacker_cv(members, y, t_logit,  C=0.1, n_seeds=1)
    results["D_logit       C=0.1 5seed"] = stacker_cv(members, y, t_logit,  C=0.1, n_seeds=5)
    base = results["A_ours  log(p) C=0.3 1seed"]
    for k, v in results.items():
        print(f"  {k:32s} BAC={v:.5f}  ({v-base:+.5f})", flush=True)

    # winning config = full Deotte (D)
    best_key = max(results, key=results.get)
    print(f"\n[stacker] best config = {best_key}  BAC={results[best_key]:.5f}", flush=True)

    if args.write_sub:
        print("[stacker] refitting winning config WITH test preds for submission...", flush=True)
        bacc, test_pred = stacker_cv(members, y, t_logit, C=0.1, n_seeds=5, return_test=True)
        sub = pd.read_csv(SAMPLE_SUB_CSV)
        sub["class"] = [CLASSES[i] for i in test_pred.argmax(1)]
        out = os.path.join(OUT_DIR, "submission.csv")
        sub.to_csv(out, index=False)
        print(f"[stacker] wrote {out}  (full-Deotte stacker, BAC={bacc:.5f})", flush=True)
        # also dump the OOF/test of the stacker so it can be inspected/collected
        json.dump({"pool": args.pool, "members": members, "bacc": float(bacc),
                   "config": "logit C=0.1 5seed"}, open(os.path.join(OUT_DIR, "stacker_info.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

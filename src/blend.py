"""The level-1 blender: multinomial logistic regression on stacked OOF probabilities.

This reproduces Deotte's final recipe adapted to 3-class: stack every model's OOF prob
matrix horizontally, fit a multinomial logreg to predict the true class, evaluate by the
SAME frozen folds (so the blend's reported CV is honest), then apply to stacked test
matrices to make the submission.

Run as a script:  python -m src.blend           # blend all available OOF
                   python -m src.blend a b c     # blend only these names
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix)

from .config import CLASSES, N_CLASSES, SAMPLE_SUB_CSV, CV_SEED
from .data import load_raw, get_y
from .cv import get_folds
from .oof import load_oof, list_oof_names


def _stack(names, which="oof"):
    """Horizontally stack OOF (or test) matrices for the given model names."""
    mats = []
    for n in names:
        oof, test = load_oof(n)
        mats.append(oof if which == "oof" else test)
    return np.hstack(mats)


def stack_log(mats: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Feed log-probabilities to the linear blender (logreg works in logit space)."""
    return np.log(np.clip(mats, eps, 1.0))


def blend(names: list[str], y: np.ndarray, C: float = 0.3):
    """Fit the meta-model with OOF-of-the-blend (nested on the same frozen folds) and
    report honest CV. Returns (cv_bacc, fitted_full_model, oof_blend, X_oof, X_test).

    The meta-logreg uses class_weight='balanced' and the headline CV is BALANCED accuracy
    (the competition metric). Without the weight the logreg maximises plain accuracy and
    under-predicts the rare STAR/QSO classes, which the balanced metric punishes."""
    X_oof = stack_log(_stack(names, "oof"))
    X_test = stack_log(_stack(names, "test"))

    folds = get_folds(y)
    oof_blend = np.zeros((len(y), N_CLASSES), dtype=np.float64)
    for tr, va in folds:
        clf = LogisticRegression(
            C=C, max_iter=1000, n_jobs=1, solver="lbfgs", random_state=CV_SEED,
            class_weight="balanced",
        )  # n_jobs=1: avoid loky thrashing; multinomial is the default for multiclass
        clf.fit(X_oof[tr], y[tr])
        oof_blend[va] = clf.predict_proba(X_oof[va])

    cv_bacc = balanced_accuracy_score(y, oof_blend.argmax(1))
    cv_acc = accuracy_score(y, oof_blend.argmax(1))      # secondary diagnostic
    macro_f1 = f1_score(y, oof_blend.argmax(1), average="macro")
    print(f"[blend] {len(names)} models | BALANCED acc={cv_bacc:.5f} "
          f"(plain acc={cv_acc:.5f} | macro-F1={macro_f1:.4f})")
    print("[blend] confusion matrix (rows=true {}):".format(CLASSES))
    print(confusion_matrix(y, oof_blend.argmax(1)))

    # refit on ALL train for the test prediction
    full = LogisticRegression(
        C=C, max_iter=1000, n_jobs=1, solver="lbfgs", random_state=CV_SEED,
        class_weight="balanced",
    ).fit(X_oof, y)
    return cv_bacc, full, oof_blend, X_oof, X_test


def _fast_score(X_oof, y, idx, tr, va, C=1.0, max_iter=1000):
    """FAST single-split blend score on a precomputed stacked matrix, for SELECTION only.
    Balanced-weighted + balanced-scored to match the real blend() objective.
    n_jobs=1 on purpose — greedy is the loop; we don't want each fit oversubscribing cores.
    `max_iter`: selection only ranks subsets, so a low cap (e.g. 150) is plenty and ~5-7x faster —
    lbfgs hitting max_iter changes the score's 4th decimal, not the RANKING the search relies on."""
    clf = LogisticRegression(C=C, max_iter=max_iter, n_jobs=1, random_state=CV_SEED,
                             class_weight="balanced")
    cols = np.concatenate([np.arange(i * N_CLASSES, (i + 1) * N_CLASSES) for i in idx])
    clf.fit(X_oof[np.ix_(tr, cols)], y[tr])
    return balanced_accuracy_score(y[va], clf.predict_proba(X_oof[np.ix_(va, cols)]).argmax(1))


def greedy_select(all_names, y, C=1.0, tol=1e-5, sel_rows=60000):
    """Caruana-style forward selection on a SINGLE split of a SUBSAMPLE (fast; same principle
    as tuning). Start from the best single model, add the one that most improves split blend acc;
    stop when no addition helps by > tol. The final honest nested-CV is done once afterward by
    blend() on FULL data. Avoids the 'dump everything' trap where weak models dilute the blend.

    Selection on ~sel_rows rows ranks subsets ~identically to full data at a fraction of the cost,
    so the whole search runs in seconds."""
    names = list(all_names)
    X_oof = stack_log(_stack(names, "oof"))      # stack once
    tr_full, va = get_folds(y)[0]                  # one split for selection
    # subsample the TRAIN side of the split for fast logreg fits (selection only)
    rng = np.random.default_rng(CV_SEED)
    tr = rng.choice(tr_full, size=min(sel_rows, len(tr_full)), replace=False)
    va = rng.choice(va, size=min(sel_rows, len(va)), replace=False)

    solo = sorted(((_fast_score(X_oof, y, [i], tr, va, C), i) for i in range(len(names))),
                  reverse=True)
    chosen_idx = [solo[0][1]]
    best = solo[0][0]
    remaining = [i for i in range(len(names)) if i != chosen_idx[0]]
    print(f"[greedy] start {names[chosen_idx[0]]}  split-acc={best:.5f}", flush=True)
    improved = True
    while improved and remaining:
        improved = False
        scored = sorted(((_fast_score(X_oof, y, chosen_idx + [i], tr, va, C), i)
                         for i in remaining), reverse=True)
        cand_acc, cand = scored[0]
        if cand_acc > best + tol:
            chosen_idx.append(cand); remaining.remove(cand); best = cand_acc; improved = True
            print(f"[greedy] + {names[cand]:22s} split-acc={best:.5f}  ({len(chosen_idx)} models)",
                  flush=True)
    chosen = [names[i] for i in chosen_idx]
    print(f"[greedy] selected {len(chosen)} models (split-acc={best:.5f}): {chosen}", flush=True)
    return chosen, best


def make_submission(full_model, X_test, out_path="subs/submission.csv"):
    import os
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pred_idx = full_model.predict_proba(X_test).argmax(1)
    sub = pd.read_csv(SAMPLE_SUB_CSV)
    sub["class"] = [CLASSES[i] for i in pred_idx]
    sub.to_csv(out_path, index=False)
    print(f"[blend] wrote {out_path}  ({len(sub)} rows)")
    return out_path


def main(argv: list[str]):
    names = argv if argv else list_oof_names()
    if not names:
        print("No OOF files found. Train at least one model first.")
        return
    print(f"[blend] members: {names}")
    train, _ = load_raw()
    y = get_y(train)
    cv_acc, full, _, _, X_test = blend(names, y)
    make_submission(full, X_test)


if __name__ == "__main__":
    main(sys.argv[1:])

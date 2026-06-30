"""Shared fold-loop harness. Every model family reuses run_cv() so the OOF contract,
the frozen folds, and the leakage-safe target encoding are implemented exactly once.

A model family provides a `fit_predict(X_tr, y_tr, X_va, X_te, seed) -> (p_va, p_te)`
callable returning class-probability matrices for the validation and test rows. The
harness handles: building features once, the fold loop, per-fold target encoding,
assembling OOF, averaging the per-fold test predictions, and scoring.
"""
from __future__ import annotations
from typing import Callable
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight

from .config import N_CLASSES, CAT_COLS, CLASSES
from .data import load_raw, get_y, build_features, TargetEncoderCV
from .cv import get_folds

# A model fn: (X_tr, y_tr, X_va, X_te, seed, sample_weight) -> (proba_va, proba_te)
# `sample_weight` is the per-row balanced weight for X_tr (None if weighting is off). The
# competition metric is BALANCED accuracy, so every family trains weighted by default — this is
# exactly what Deotte does (sample_weight='balanced'), the standard way to optimise the balanced
# objective inside training rather than via post-hoc threshold hacks.
ModelFn = Callable[[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, int, "np.ndarray | None"], tuple]


def _apply_te(frame: pd.DataFrame, te: "TargetEncoderCV") -> pd.DataFrame:
    """Add the te_* columns to `frame` in ONE concat (not a per-column insert loop, which on a
    wide cat bank triggers thousands of DataFrame-fragmentation warnings + is slow). Returns a
    fresh, de-fragmented frame."""
    enc = te.transform(frame)
    enc.index = frame.index
    return pd.concat([frame, enc], axis=1, copy=False)


def balanced_weights(y_tr: np.ndarray) -> np.ndarray:
    """sklearn's 'balanced' sample weights: n / (n_classes * class_count) per row.
    Up-weights the rare classes (STAR/QSO) so each class contributes equally to the loss,
    aligning training with the BALANCED-accuracy metric."""
    return compute_sample_weight("balanced", y_tr)


def run_cv(model_fn: ModelFn, seed: int = 42, use_target_encoding: bool = True,
           te_smoothing: float = 20.0, sample: int | None = None, verbose: bool = True,
           feature_set: str = "full", keep_extra_cats: bool = False,
           use_sample_weights: bool = True, te_max_card: int | None = None):
    """Run the frozen-fold CV for one model. Returns (oof, test_pred, cv_bacc, info).

    The headline score `cv_bacc` is BALANCED accuracy (the competition metric).

    `sample`: if set, subsample the training rows for a fast local smoke-test. NOTE this
    breaks the OOF row-count contract on purpose — use ONLY for code-path testing, never
    to produce a real OOF file for the blend.
    `feature_set`: column subset (see build_features) — the Tier-4 decorrelation lever.
    `keep_extra_cats`: when target-encoding is OFF (e.g. CatBoost, which encodes cats natively),
    KEEP extra category columns like `sky_cell` instead of dropping them, so the model can use
    them natively. Without this, an extra-cat feature set (e.g. raw_sky) collapses to raw for a
    no-TE model. Ignored when use_target_encoding=True (then the te_* cols carry the signal).
    `use_sample_weights`: train each fold with balanced sample weights (default True) — the
    metric is balanced accuracy, so weight the rare classes up. Pass False only to reproduce
    an old unweighted run.
    """
    train, test = load_raw()
    if sample is not None:
        train = train.sample(n=sample, random_state=seed).reset_index(drop=True)

    y = get_y(train)
    X = build_features(train, feature_set=feature_set)
    X_test_full = build_features(test, feature_set=feature_set)

    folds = get_folds(y)
    oof = np.zeros((len(y), N_CLASSES), dtype=np.float64)
    test_pred = np.zeros((len(test), N_CLASSES), dtype=np.float64)

    # Any EXTRA category column beyond CAT_COLS (e.g. 'sky_cell' in the 'rich' set) is
    # target-encoded in-fold then dropped, so no model ever sees the raw string. CatBoost
    # still gets the two named CAT_COLS natively (it sets use_target_encoding=False).
    extra_cats = [c for c in X.columns
                  if c not in CAT_COLS and str(X[c].dtype) == "category"]
    # CARDINALITY CAP (Deotte's TE_MAX_CARDINALITY=5000): drop ultra-high-card cats before TE —
    # their cells are near-empty so the TE returns mostly prior-noise. Computed once on full X.
    if te_max_card is not None and extra_cats:
        too_big = [c for c in extra_cats if X[c].nunique() > te_max_card]
        if too_big:
            X = X.drop(columns=too_big)
            X_test_full = X_test_full.drop(columns=too_big)   # keep test frame aligned with train
            extra_cats = [c for c in extra_cats if c not in too_big]
            if verbose:
                print(f"[cv] dropped {len(too_big)} cats > {te_max_card} levels "
                      f"(card cap): {too_big[:6]}{'...' if len(too_big) > 6 else ''}", flush=True)

    for k, (tr, va) in enumerate(folds):
        X_tr, X_va = X.iloc[tr].copy(), X.iloc[va].copy()
        y_tr = y[tr]
        X_te = X_test_full.copy()

        if use_target_encoding:
            te = TargetEncoderCV(CAT_COLS + extra_cats, N_CLASSES,
                                 smoothing=te_smoothing).fit(X_tr, y_tr)
            X_tr = _apply_te(X_tr, te); X_va = _apply_te(X_va, te); X_te = _apply_te(X_te, te)
        # drop raw extra-category strings (their te_* encodings now carry the signal).
        # EXCEPTION: keep_extra_cats (no-TE models like CatBoost) keeps them so the model can
        # use the extra category (e.g. sky_cell) natively instead of collapsing to the raw set.
        if extra_cats and not keep_extra_cats:
            X_tr.drop(columns=extra_cats, inplace=True)
            X_va.drop(columns=extra_cats, inplace=True)
            X_te.drop(columns=extra_cats, inplace=True)

        sw = balanced_weights(y_tr) if use_sample_weights else None
        p_va, p_te = model_fn(X_tr, y_tr, X_va, X_te, seed, sw)
        oof[va] = p_va
        test_pred += p_te / len(folds)

        if verbose:
            fb = balanced_accuracy_score(y[va], p_va.argmax(1))
            print(f"  fold {k}: bacc={fb:.5f}")

    cv_bacc = balanced_accuracy_score(y, oof.argmax(1))
    cv_acc = accuracy_score(y, oof.argmax(1))      # tracked as a secondary diagnostic
    macro_f1 = f1_score(y, oof.argmax(1), average="macro")
    cm = confusion_matrix(y, oof.argmax(1))
    if verbose:
        print(f"[cv] BALANCED acc={cv_bacc:.5f}  (plain acc={cv_acc:.5f}  macro-F1={macro_f1:.4f})")
        print(f"[cv] confusion (rows=true {CLASSES}):\n{cm}")
    info = {"cv_bacc": cv_bacc, "cv_acc": cv_acc, "macro_f1": macro_f1, "confusion": cm.tolist()}
    return oof, test_pred, cv_bacc, info


def score_one_split(model_fn: ModelFn, seed: int = 42, use_target_encoding: bool = True,
                    te_smoothing: float = 20.0, sample: int = 30000, val_frac: float = 0.2,
                    feature_set: str = "full", keep_extra_cats: bool = False,
                    use_sample_weights: bool = True, te_max_card: int | None = None):
    """FAST tuning objective: a SINGLE stratified train/valid split (not 5-fold).

    For HYPERPARAMETER tuning we only need the RELATIVE ranking of param sets, and a single
    split ranks them ~identically to a full 5-fold at 1/5th the cost. The expensive 5-fold is
    reserved for the final OOF (run_cv), which must be honest. Returns validation BALANCED
    accuracy (the competition metric — tune for what you're scored on).

    Reuses the FIRST frozen fold as the split, so tuning is deterministic and uses the same
    encoder logic as the real run (no leakage: TE fit on the train side only). `feature_set`
    MUST match the final run_cv's feature_set or tuning optimises the wrong column space.
    """
    train, _ = load_raw()
    if sample is not None:
        train = train.sample(n=sample, random_state=seed).reset_index(drop=True)
    y = get_y(train)
    X = build_features(train, feature_set=feature_set)

    extra_cats = [c for c in X.columns
                  if c not in CAT_COLS and str(X[c].dtype) == "category"]
    if te_max_card is not None and extra_cats:     # same card cap as run_cv (tune the SAME columns)
        too_big = [c for c in extra_cats if X[c].nunique() > te_max_card]
        if too_big:
            X = X.drop(columns=too_big)
            extra_cats = [c for c in extra_cats if c not in too_big]

    tr, va = get_folds(y)[0]                      # one split is enough for ranking params
    X_tr, X_va = X.iloc[tr].copy(), X.iloc[va].copy()
    y_tr, y_va = y[tr], y[va]

    if use_target_encoding:
        te = TargetEncoderCV(CAT_COLS + extra_cats, N_CLASSES,
                             smoothing=te_smoothing).fit(X_tr, y_tr)
        X_tr = _apply_te(X_tr, te); X_va = _apply_te(X_va, te)
    if extra_cats and not keep_extra_cats:
        X_tr.drop(columns=extra_cats, inplace=True)
        X_va.drop(columns=extra_cats, inplace=True)

    # model_fn predicts both "val" and "test"; for tuning we pass X_va as the test slot too
    sw = balanced_weights(y_tr) if use_sample_weights else None
    p_va, _ = model_fn(X_tr, y_tr, X_va, X_va, seed, sw)
    return balanced_accuracy_score(y_va, p_va.argmax(1))


def select_topk(make_fit_fn, param_list, seed=42, use_target_encoding=True,
                feature_set="full", sample=None, verbose=True, te_max_card=None):
    """EXPLOITATION-phase final tuning: re-rank the top-K Optuna param sets on a WIDER sample
    before committing to the final 5-fold OOF. Each candidate is scored by score_one_split with
    `sample=None` (the FULL-data fold-0 split, ~460k train rows) — far more rows than the 50k used
    during the broad search, so the winner is chosen on near-full-scale data.

    Why this exists: the cheap single-split search (50k) ranks params well for the BROAD sweep, but
    its top few candidates are statistically close; a param set can win on 50k yet not at full scale.
    Re-ranking only the top-K on the full split is the cheap way to pick the genuinely-strongest
    config without running a full 5-fold per candidate. Returns the winning param dict.

    `sample`: rows for the re-rank split (None = full fold-0 split, the intended 'wider' setting).
    """
    scored = []
    for i, params in enumerate(param_list):
        acc = score_one_split(make_fit_fn(params), seed=seed,
                              use_target_encoding=use_target_encoding,
                              feature_set=feature_set, sample=sample, te_max_card=te_max_card)
        scored.append((acc, i, params))
        if verbose:
            n = "full-split" if sample is None else f"{sample}-split"
            print(f"[select] cand {i+1}/{len(param_list)} ({n}) acc={acc:.5f}", flush=True)
    scored.sort(reverse=True, key=lambda t: t[0])
    best_acc, best_i, best_params = scored[0]
    if verbose:
        print(f"[select] winner = cand {best_i+1} with wider-split acc={best_acc:.5f}", flush=True)
        print(f"[select] winning params = {best_params}", flush=True)
    return best_params


def drop_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    """Convenience for models that can't take raw string categoricals: keep numeric
    cols + any te_* encodings, drop the raw category columns."""
    return X.drop(columns=[c for c in CAT_COLS if c in X.columns])


def pick_torch_device():
    """Return 'cuda' only if a CUDA op actually executes (Kaggle sometimes assigns a GPU
    whose compute capability the installed torch wasn't built for -> CUDA calls crash).
    Falls back to 'cpu' so a net job degrades gracefully instead of erroring out."""
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    try:
        _ = (torch.zeros(8, device="cuda") + 1).sum().item()
        return "cuda"
    except Exception as e:  # e.g. cudaErrorNoKernelImageForDevice on an unsupported GPU
        print(f"[device] CUDA present but unusable ({type(e).__name__}); falling back to CPU")
        return "cpu"

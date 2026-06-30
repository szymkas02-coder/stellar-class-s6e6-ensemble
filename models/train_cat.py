"""Wave 1, model #3 — CatBoost (Tier-1 core, light Optuna).

What it is: gradient-boosted trees with ORDERED target encoding built in — it handles raw
categoricals natively and leakage-safely, which is ideal here since our two categoricals are
strong synthetic priors. We therefore feed it the RAW category columns (cat_features) and skip
our own target encoding for it, giving genuinely different feature treatment from XGB/LGBM.

Run:  python -m models.train_cat --seed 42 --trials 25
"""
from __future__ import annotations
import argparse
import numpy as np
from catboost import CatBoostClassifier, Pool

from src.config import N_CLASSES, CAT_COLS
from src.trainer import run_cv, score_one_split
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(params: dict):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # use CatBoost's native categorical handling on EVERY category column present —
        # the two CAT_COLS plus any extra category (e.g. sky_cell from raw_sky, which the
        # trainer keeps for us via keep_extra_cats). CatBoost's ordered TE encodes them
        # leakage-safely and DIFFERENTLY from our smoothed TE → extra blend decorrelation.
        cat_cols = [c for c in X_tr.columns if str(X_tr[c].dtype) == "category"
                    or c in CAT_COLS]
        cat_idx = [X_tr.columns.get_loc(c) for c in cat_cols]
        for frame in (X_tr, X_va, X_te):
            for c in cat_cols:
                if c in frame.columns:
                    frame[c] = frame[c].astype(str)
        p = dict(params)
        n_iter = p.pop("iterations", 800)
        model = CatBoostClassifier(
            iterations=n_iter, loss_function="MultiClass", random_seed=seed,
            verbose=False, allow_writing_files=False, **p)
        model.fit(Pool(X_tr, y_tr, cat_features=cat_idx, weight=sample_weight))
        return (model.predict_proba(Pool(X_va, cat_features=cat_idx)),
                model.predict_proba(Pool(X_te, cat_features=cat_idx)))
    return fit_predict


DEFAULT_PARAMS = dict(
    iterations=900, depth=8, learning_rate=0.05, l2_leaf_reg=3.0,
    random_strength=1.0, bagging_temperature=1.0,
)


def tune(n_trials, seed, sample, tune_timeout=None, topk=1, feature_set="full"):
    import optuna, time
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        params = dict(
            iterations=trial.suggest_int("iterations", 400, 1000, step=100),
            depth=trial.suggest_int("depth", 5, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            random_strength=trial.suggest_float("random_strength", 0.0, 3.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
        )
        # CatBoost does its own categorical encoding -> turn off trainer's target encoding;
        # keep_extra_cats so sky_cell (raw_sky) reaches CatBoost as a native categorical.
        return score_one_split(_make_fit_fn(params), seed=seed, sample=sample,
                               use_target_encoding=False, feature_set=feature_set,
                               keep_extra_cats=True)

    def _log(s_, t_):
        print(f"[tune] trial {t_.number+1}/{n_trials}  acc={t_.value}  "
              f"best={s_.best_value:.5f}  elapsed={time.time()-t0:.0f}s", flush=True)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials, callbacks=[_log], timeout=tune_timeout)
    print(f"[tune] best subsample BALANCED acc={study.best_value:.5f}\n[tune] best={study.best_params}")
    done = [t for t in study.trials if t.value is not None]
    done.sort(key=lambda t: t.value, reverse=True)
    return [t.params for t in done[:max(1, topk)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--tune-sample", type=int, default=50000)
    ap.add_argument("--tune-timeout", type=int, default=1200)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--topk", type=int, default=1,
                    help="re-rank top-K tuned params on a WIDER sample before final fit (1 = off)")
    ap.add_argument("--rerank-sample", type=int, default=None,
                    help="rows for the top-K re-rank split (None = full fold-0 split)")
    ap.add_argument("--features", default="full", help="feature set (full/raw/raw_sky/rich/...)")
    ap.add_argument("--suffix", default="", help="name suffix to distinguish feature variants")
    ap.add_argument("--te-max-card", type=int, default=None,
                    help="drop categoricals with > this many levels (Deotte uses 5000)")
    args = ap.parse_args()

    name = f"cat{('_'+args.suffix) if args.suffix else ''}_s{args.seed}"
    if args.trials > 0 and args.sample is None:
        topk_params = tune(args.trials, args.seed, args.tune_sample, args.tune_timeout,
                           topk=args.topk, feature_set=args.features)
        if args.topk > 1 and len(topk_params) > 1:
            from src.trainer import select_topk
            print(f"[run] re-ranking top-{len(topk_params)} params on the wider sample "
                  f"({'full split' if args.rerank_sample is None else args.rerank_sample})", flush=True)
            best = select_topk(_make_fit_fn, topk_params, seed=args.seed,
                               use_target_encoding=False, feature_set=args.features,
                               sample=args.rerank_sample)
        else:
            best = topk_params[0]
        params = {**DEFAULT_PARAMS, **best}
    else:
        params = DEFAULT_PARAMS
        print("[tune] skipped — defaults")

    print(f"[run] full 5-fold OOF for {name} ({args.features})")
    oof, test_pred, cv_acc, info = run_cv(_make_fit_fn(params), seed=args.seed,
                                          use_target_encoding=False, sample=args.sample,
                                          feature_set=args.features, keep_extra_cats=True,
                                          te_max_card=args.te_max_card)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "catboost", "params": params, "features": args.features,
                       "macro_f1": info["macro_f1"],
                       "tune": {"trials": args.trials, "tune_sample": args.tune_sample,
                                "topk": args.topk}})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()

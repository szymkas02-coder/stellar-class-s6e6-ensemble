"""Wave 1, model #2 — LightGBM (Tier-1 core, light Optuna).

What it is: gradient-boosted trees grown leaf-wise (vs XGB's level-wise), which makes it
the fastest of the big-3 GBDTs and gives slightly different splits -> useful blend diversity.

Run:  python -m models.train_lgbm --seed 42 --trials 25
"""
from __future__ import annotations
import argparse
import numpy as np
import lightgbm as lgb

from src.config import N_CLASSES
from src.trainer import run_cv, drop_categoricals, score_one_split
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(params: dict):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        p = dict(params)
        p.update(objective="multiclass", num_class=N_CLASSES, metric="multi_logloss",
                 seed=seed, verbosity=-1, n_jobs=-1)
        n_rounds = p.pop("n_estimators", 700)
        dtr = lgb.Dataset(Xtr, label=y_tr, weight=sample_weight)
        booster = lgb.train(p, dtr, num_boost_round=n_rounds)
        return booster.predict(Xva), booster.predict(Xte)
    return fit_predict


DEFAULT_PARAMS = dict(
    n_estimators=800, num_leaves=63, learning_rate=0.05,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    min_child_samples=40, reg_lambda=1.0, reg_alpha=0.0,
)


def tune(n_trials, seed, sample, tune_timeout=None, feature_set="full", topk=1):
    import optuna, time
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 400, 1000, step=100),
            num_leaves=trial.suggest_int("num_leaves", 31, 255),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
            bagging_fraction=trial.suggest_float("bagging_fraction", 0.6, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            bagging_freq=1,
        )
        return score_one_split(_make_fit_fn(params), seed=seed, sample=sample,
                               feature_set=feature_set)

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
    ap.add_argument("--features", default="full", help="full/mags_only/colours/poly/rich/raw")
    ap.add_argument("--boosting", default="gbdt", help="gbdt or dart (decorrelated trees)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--topk", type=int, default=1,
                    help="re-rank top-K tuned params on a WIDER sample before final fit (1 = off)")
    ap.add_argument("--rerank-sample", type=int, default=None,
                    help="rows for the top-K re-rank split (None = full fold-0 split)")
    args = ap.parse_args()

    name = f"lgbm{('_'+args.suffix) if args.suffix else ''}_s{args.seed}"
    if args.trials > 0 and args.sample is None:
        topk_params = tune(args.trials, args.seed, args.tune_sample, args.tune_timeout,
                           feature_set=args.features, topk=args.topk)
        if args.topk > 1 and len(topk_params) > 1:
            from src.trainer import select_topk
            print(f"[run] re-ranking top-{len(topk_params)} params on the wider sample "
                  f"({'full split' if args.rerank_sample is None else args.rerank_sample})", flush=True)
            best = select_topk(_make_fit_fn, topk_params, seed=args.seed,
                               feature_set=args.features, sample=args.rerank_sample)
        else:
            best = topk_params[0]
        params = {**DEFAULT_PARAMS, **best}
    else:
        params = DEFAULT_PARAMS
        print("[tune] skipped — defaults")
    params["boosting"] = args.boosting

    print(f"[run] full 5-fold OOF for {name} ({args.features}, {args.boosting})")
    oof, test_pred, cv_acc, info = run_cv(_make_fit_fn(params), seed=args.seed,
                                          sample=args.sample, feature_set=args.features)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "lightgbm", "params": params, "features": args.features,
                       "macro_f1": info["macro_f1"],
                       "tune": {"trials": args.trials, "tune_sample": args.tune_sample,
                                "topk": args.topk, "boosting": args.boosting}})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()

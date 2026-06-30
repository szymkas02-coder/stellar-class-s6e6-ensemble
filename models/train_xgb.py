"""Wave 1, model #1 — XGBoost (Tier-1 core, light Optuna).

What it is: gradient-boosted decision trees, the classic strong Kaggle tabular learner.
It builds trees sequentially, each correcting the previous ensemble's errors. Handles the
redshift/colour interactions natively (trees split on them), so it's our headline model.

Tuning: light Optuna (~25 trials, TPE + MedianPruner) optimising frozen-fold CV accuracy
on a subsample, then a full 5-fold run with the best params to produce the real OOF.

Run locally (smoke):   python -m models.train_xgb --sample 20000 --trials 5
Run for real:          python -m models.train_xgb --seed 42 --trials 25
On Kaggle: same, as a kernel attached to comp data + the workspace dataset.
"""
from __future__ import annotations
import argparse
import numpy as np
import xgboost as xgb

from src.config import N_CLASSES
from src.trainer import run_cv, drop_categoricals, score_one_split
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(params: dict, device: str = "cpu"):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        dtr = xgb.DMatrix(Xtr, label=y_tr, weight=sample_weight)
        dva = xgb.DMatrix(Xva)
        dte = xgb.DMatrix(Xte)
        p = dict(params)
        p.update(objective="multi:softprob", num_class=N_CLASSES, eval_metric="mlogloss",
                 seed=seed, tree_method="hist", device=device)
        n_rounds = p.pop("n_estimators", 600)
        # DART TRAINING is ~O(rounds^2) (each new tree re-weights vs a dropped-out subset of all
        # prior trees), so at 577k rows x 5 folds it crawls — a 900-round DART final fit ran >1h.
        # Cap rounds hard for DART so it actually finishes; DART is a low-value diversity probe
        # (solo ~0.9606, WEAKER than our rich/standard GBDTs ~0.967), not worth a long fit.
        if p.get("booster") == "dart":
            n_rounds = min(n_rounds, 300)
        booster = xgb.train(p, dtr, num_boost_round=n_rounds)
        return booster.predict(dva), booster.predict(dte)
    return fit_predict


DEFAULT_PARAMS = dict(
    n_estimators=700, max_depth=8, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
    reg_lambda=1.0, reg_alpha=0.0,
)


def tune(n_trials: int, seed: int, sample: int, tune_timeout: int | None = None,
         feature_set: str = "full", topk: int = 1, device: str = "cpu",
         te_max_card: int | None = None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 300, 1200, step=100),
            max_depth=trial.suggest_int("max_depth", 5, 13),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 30),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 30.0, log=True),
        )
        return score_one_split(_make_fit_fn(params, device), seed=seed, sample=sample,
                               feature_set=feature_set, te_max_card=te_max_card)

    import time
    t0 = time.time()

    def _log(study_, trial_):
        print(f"[tune] trial {trial_.number+1}/{n_trials}  acc={trial_.value}  "
              f"best={study_.best_value:.5f}  elapsed={time.time()-t0:.0f}s", flush=True)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials, callbacks=[_log],
                   timeout=tune_timeout, show_progress_bar=False)
    print(f"[tune] best subsample BALANCED acc={study.best_value:.5f}")
    print(f"[tune] best params={study.best_params}")
    return _topk_params(study, topk)


def _topk_params(study, topk):
    """Top-K completed trials' params, best first — for the wider-sample re-rank."""
    done = [t for t in study.trials if t.value is not None]
    done.sort(key=lambda t: t.value, reverse=True)
    return [t.params for t in done[:max(1, topk)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=30, help="Optuna trials (0 = use defaults)")
    ap.add_argument("--tune-sample", type=int, default=50000, help="rows used during tuning")
    ap.add_argument("--tune-timeout", type=int, default=1200, help="max seconds for the Optuna loop")
    ap.add_argument("--sample", type=int, default=None, help="subsample full run (SMOKE ONLY)")
    ap.add_argument("--features", default="full", help="feature_set: full/mags_only/colours/poly/rich/raw")
    ap.add_argument("--booster", default="gbtree", help="gbtree or dart (decorrelated trees)")
    ap.add_argument("--suffix", default="", help="name suffix to keep variant OOFs distinct")
    ap.add_argument("--topk", type=int, default=1,
                    help="re-rank the top-K tuned param sets on a WIDER sample before the final fit "
                         "(exploitation-phase final tuning; 1 = old behaviour, no re-rank)")
    ap.add_argument("--rerank-sample", type=int, default=None,
                    help="rows for the top-K re-rank split (None = full fold-0 split, ~460k)")
    ap.add_argument("--gpu", action="store_true",
                    help="use xgboost device='cuda' (GPU hist) — fast heavy tuning on wide feature sets")
    ap.add_argument("--te-max-card", type=int, default=None,
                    help="drop target-encoded cat columns with > this many levels (wide rawsky3 banks)")
    args = ap.parse_args()

    device = "cuda" if args.gpu else "cpu"
    name = f"xgb{('_'+args.suffix) if args.suffix else ''}_s{args.seed}"

    if args.trials > 0 and args.sample is None:
        topk_params = tune(args.trials, args.seed, args.tune_sample, args.tune_timeout,
                           feature_set=args.features, topk=args.topk, device=device,
                           te_max_card=args.te_max_card)
        if args.topk > 1 and len(topk_params) > 1:
            from src.trainer import select_topk
            print(f"[run] re-ranking top-{len(topk_params)} params on the wider sample "
                  f"({'full split' if args.rerank_sample is None else args.rerank_sample})", flush=True)
            best = select_topk(lambda p: _make_fit_fn(p, device), topk_params, seed=args.seed,
                               feature_set=args.features, sample=args.rerank_sample,
                               te_max_card=args.te_max_card)
        else:
            best = topk_params[0]
        params = {**DEFAULT_PARAMS, **best}
    else:
        params = DEFAULT_PARAMS
        print("[tune] skipped — using default params")
    params["booster"] = args.booster

    print(f"[run] full 5-fold OOF for {name} ({args.features}, {args.booster}, device={device}) with {params}")
    oof, test_pred, cv_bacc, info = run_cv(_make_fit_fn(params, device), seed=args.seed,
                                           sample=args.sample, feature_set=args.features,
                                           te_max_card=args.te_max_card)

    if args.sample is None:  # only save a real, contract-valid OOF
        train, _ = load_raw()
        y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_bacc,
                 meta={"family": "xgboost", "params": params, "features": args.features,
                       "cv_bacc": cv_bacc, "cv_acc_plain": info["cv_acc"],
                       "macro_f1": info["macro_f1"], "weighted": True,
                       "tune": {"trials": args.trials, "tune_sample": args.tune_sample,
                                "topk": args.topk, "booster": args.booster}})
    else:
        print("[run] sample mode — OOF NOT saved (would violate row-count contract)")


if __name__ == "__main__":
    main()

"""Wave 2 — classical ML for diversity (Tier-2, NO tuning, one sane config each).

These are cheap and have error patterns unlike boosting, so they lift the blend even when
their solo CV is lower. Each writes its own OOF file. Pick which to run with --models.

  histgb : sklearn HistGradientBoosting — native histogram GBDT, different impl than the big-3
  rf     : RandomForest — bagged deep trees, different bias/variance than boosting
  et     : ExtraTrees — extremely randomized forest, even more decorrelated from RF
  logreg : multinomial logistic regression on standardized features — the one LINEAR member
  knn    : k-nearest neighbours in standardized colour space — pure geometry, zero assumptions

Run:  python -m models.train_classical --models histgb rf et logreg knn --seed 42
"""
from __future__ import annotations
import argparse
import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.trainer import run_cv, score_one_split, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _proba(clf_factory, scale=False):
    """Wrap an sklearn classifier into the trainer's fit_predict contract.
    Passes balanced sample_weight to the bare estimator's .fit() when possible (metric is
    balanced accuracy). Skips weighting for scaled Pipelines, where forwarding the weight
    needs fragile step__sample_weight routing — these are Tier-2 diversity members."""
    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        clf = clf_factory(seed)
        if scale:
            clf = make_pipeline(StandardScaler(), clf)
            clf.fit(Xtr, y_tr)            # pipeline: skip weight routing
        else:
            try:
                clf.fit(Xtr, y_tr, sample_weight=sample_weight)
            except TypeError:             # estimator doesn't accept sample_weight
                clf.fit(Xtr, y_tr)
        return clf.predict_proba(Xva), clf.predict_proba(Xte)
    return fit_predict


FACTORIES = {
    "histgb": (lambda s: HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.06, max_depth=None, max_leaf_nodes=63,
        l2_regularization=1.0, random_state=s), False),
    "rf": (lambda s: RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=5, max_features="sqrt",
        n_jobs=-1, random_state=s), False),
    "et": (lambda s: ExtraTreesClassifier(
        n_estimators=500, max_depth=None, min_samples_leaf=5, max_features="sqrt",
        n_jobs=-1, random_state=s), False),
    "logreg": (lambda s: LogisticRegression(
        C=1.0, max_iter=2000, n_jobs=-1, random_state=s), True),
    "knn": (lambda s: KNeighborsClassifier(n_neighbors=50, weights="distance", n_jobs=-1), True),
    # Tier-3 stronger/different tree variants
    "deep_et": (lambda s: ExtraTreesClassifier(
        n_estimators=1000, max_depth=None, min_samples_leaf=2, max_features=0.5,
        n_jobs=-1, random_state=s), False),
    "entropy_rf": (lambda s: RandomForestClassifier(
        n_estimators=600, criterion="entropy", min_samples_leaf=3, max_features="sqrt",
        class_weight="balanced_subsample", n_jobs=-1, random_state=s), False),
}
FAMILY = {"histgb": "histgb", "rf": "randomforest", "et": "extratrees",
          "logreg": "logreg", "knn": "knn", "deep_et": "extratrees", "entropy_rf": "randomforest"}


# --- Optuna tuner for the forest models (ExtraTrees / RandomForest) -----------------
# "Tune to the limit" (user 2026-06-26): forests have real headroom on the rich rawsky3 feature
# bank. Single-split objective (the project's tuning principle — ~5x cheaper, same ranking).
def _forest_factory(model, params):
    Clf = ExtraTreesClassifier if model in ("et", "deep_et") else RandomForestClassifier
    return lambda s: Clf(n_jobs=-1, random_state=s, **params)


def tune_forest(model, n_trials, seed, sample, tune_timeout=None, feature_set="full",
                te_max_card=None):
    import optuna, time
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 400, 1600, step=200),
            max_depth=trial.suggest_int("max_depth", 14, 44),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 12),
            max_features=trial.suggest_float("max_features", 0.2, 0.8),
            criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
        )
        return score_one_split(_proba(_forest_factory(model, params), scale=False),
                               seed=seed, sample=sample, feature_set=feature_set,
                               te_max_card=te_max_card)

    def _log(s_, t_):
        print(f"[tune] trial {t_.number+1}/{n_trials}  bacc={t_.value}  "
              f"best={s_.best_value:.5f}  elapsed={time.time()-t0:.0f}s", flush=True)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=n_trials, callbacks=[_log], timeout=tune_timeout)
    print(f"[tune] best subsample BALANCED acc={study.best_value:.5f}\n[tune] best={study.best_params}")
    return study.best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(FACTORIES), choices=list(FACTORIES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--features", default="full", help="full/mags_only/colours/poly")
    ap.add_argument("--suffix", default="", help="name suffix to keep variant OOFs distinct")
    ap.add_argument("--te-max-card", type=int, default=None,
                    help="drop categoricals with > this many levels before TE (Deotte uses 5000)")
    ap.add_argument("--trials", type=int, default=0,
                    help="Optuna trials for FOREST models (et/rf/deep_et); 0 = use fixed factory")
    ap.add_argument("--tune-sample", type=int, default=50000)
    ap.add_argument("--tune-timeout", type=int, default=None, help="seconds cap for the Optuna study")
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    for m in args.models:
        factory, scale = FACTORIES[m]
        sfx = f"_{args.suffix}" if args.suffix else ""
        name = f"{m}{sfx}_s{args.seed}"
        tuned = None
        if args.trials > 0 and m in ("et", "rf", "deep_et") and args.sample is None:
            print(f"\n=== TUNING {name} ({args.features}, {args.trials} trials) ===", flush=True)
            best = tune_forest(m, args.trials, args.seed, args.tune_sample, args.tune_timeout,
                               feature_set=args.features, te_max_card=args.te_max_card)
            factory = _forest_factory(m, best); tuned = best
        print(f"\n=== {name} ({args.features}) ===", flush=True)
        oof, test_pred, cv_acc, info = run_cv(_proba(factory, scale), seed=args.seed,
                                              sample=args.sample, feature_set=args.features,
                                              te_max_card=args.te_max_card)
        if args.sample is None:
            save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                     meta={"family": FAMILY[m], "features": args.features,
                           "macro_f1": info["macro_f1"], "tuned": tuned})
        else:
            print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()

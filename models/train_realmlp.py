"""Wave C — RealMLP (Tier-2 diversity, GPU). Requires `pytabkit` (kernel pip-installs it).

What it is: RealMLP-TD ("tuned defaults") is a regularized tabular MLP with carefully chosen default
hyperparameters + preprocessing (from Holzmüller et al. "Better by Default"). Deotte specifically
advertised RealMLP for THIS competition — it was his #1 single model (best CV ~0.9544 in his table).
Its whole point is strong performance WITHOUT tuning, which fits our no-tune diversity tier perfectly.

Uses pytabkit's sklearn-style RealMLP_TD_Classifier; it auto-selects GPU and does its own
preprocessing + early-stopping val split, so we hand it the raw numeric features (drop_categoricals;
it can take our te_* encodings as plain numerics).

Run (Kaggle GPU):  python -m models.train_realmlp --seed 42
Local smoke:       (skipped — pytabkit not installed locally)
"""
from __future__ import annotations
import argparse
import numpy as np

from src.trainer import run_cv, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _make_fit_fn(n_epochs, variant="td"):
    # import inside so local runs without pytabkit don't fail at module load
    if variant == "tds":
        try:
            from pytabkit import RealMLP_TD_S_Classifier as Clf
        except Exception:
            from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_S_Classifier as Clf
    else:
        try:
            from pytabkit import RealMLP_TD_Classifier as Clf
        except Exception:
            from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_Classifier as Clf

    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        # ⚠️ sample_weight NOT wired — UNLIKE train_mlp/train_tabm (hand-rolled loops, weighted).
        # pytabkit's RealMLP_TD_Classifier.fit(X, y, X_val, y_val, cat_features) has NO sample_weight
        # arg; balanced weighting would need its lower-level custom-loss API (a real change, not a
        # one-liner). Until then this stays effectively unweighted on a BALANCED-accuracy metric.
        # See LEARNINGS.md "net loss-weighting" note + local_leaderboard_balanced.md.
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        clf = Clf(random_state=seed, n_cv=1, n_epochs=n_epochs)  # device auto -> GPU
        clf.fit(Xtr.values, y_tr)
        return clf.predict_proba(Xva.values), clf.predict_proba(Xte.values)
    return fit_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-epochs", type=int, default=256)  # RealMLP-TD default-ish
    ap.add_argument("--variant", default="td", choices=["td", "tds"], help="td or td-s (simpler)")
    ap.add_argument("--features", default="full", help="feature set (full/raw/raw_sky/rich/...)")
    ap.add_argument("--suffix", default="", help="name suffix to distinguish feature variants")
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    base = f"realmlp{'_tds' if args.variant=='tds' else ''}"
    name = f"{base}{('_'+args.suffix) if args.suffix else ''}_s{args.seed}"
    fit_fn = _make_fit_fn(args.n_epochs, args.variant)
    print(f"[run] full 5-fold OOF for {name} ({args.features})", flush=True)
    oof, test_pred, cv_acc, info = run_cv(fit_fn, seed=args.seed, sample=args.sample,
                                          feature_set=args.features)
    if args.sample is None:
        train, _ = load_raw(); y = get_y(train)
        save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                 meta={"family": "realmlp", "features": args.features,
                       "macro_f1": info["macro_f1"]})
    else:
        print("[run] sample mode — OOF NOT saved")


if __name__ == "__main__":
    main()

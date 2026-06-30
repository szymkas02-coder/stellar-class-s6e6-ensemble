"""Wave A — simple, cheap, MAXIMALLY DECORRELATED models (Tier-2 diversity, CPU, no tuning).

logreg was the single best diversity add to the blend (corr ~0.95, lowest in the pool) despite the
worst solo CV. This batch adds more models with DIFFERENT decision geometry — each makes errors
unlike the trees/nets, which is exactly what lifts a level-1 blend. Solo CV doesn't matter here;
decorrelation does.

  logreg_poly : logistic regression on degree-2 polynomial (interaction) features — still linear in
                params but a curved boundary; different from plain logreg.
  sgd_log     : SGD-trained logistic (different optimizer/regularization path -> slightly different).
  lda         : Linear Discriminant Analysis — generative, assumes shared-cov Gaussians; very
                different inductive bias from discriminative logreg.
  qda         : Quadratic Discriminant Analysis — per-class covariance -> curved boundary, generative.
  gnb         : Gaussian Naive Bayes — independence assumption; crude but maximally different errors.
  knn_cos     : KNN with a different k + cosine-ish (we use larger k, uniform weights) for variety.

Run:  python -m models.train_linear --models logreg_poly sgd_log lda qda gnb knn_cos --seed 42
"""
from __future__ import annotations
import argparse
import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline

from src.trainer import run_cv, drop_categoricals
from src.oof import save_oof
from src.data import load_raw, get_y


def _proba(factory, scale=True):
    def fit_predict(X_tr, y_tr, X_va, X_te, seed, sample_weight=None):
        Xtr, Xva, Xte = map(drop_categoricals, (X_tr, X_va, X_te))
        clf = factory(seed)
        if scale:
            clf = make_pipeline(StandardScaler(), clf)
            clf.fit(Xtr, y_tr)            # pipeline: skip fragile weight routing
        else:
            try:
                clf.fit(Xtr, y_tr, sample_weight=sample_weight)
            except TypeError:
                clf.fit(Xtr, y_tr)
        return clf.predict_proba(Xva), clf.predict_proba(Xte)
    return fit_predict


FACTORIES = {
    "logreg_poly": (lambda s: make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LogisticRegression(C=0.5, max_iter=3000, n_jobs=-1, random_state=s)), True),
    # SGD log_loss isn't calibrated for proba by default -> wrap in calibration
    "sgd_log": (lambda s: CalibratedClassifierCV(
        SGDClassifier(loss="log_loss", alpha=1e-4, random_state=s), cv=3), True),
    "lda": (lambda s: LinearDiscriminantAnalysis(), True),
    "qda": (lambda s: QuadraticDiscriminantAnalysis(reg_param=0.01), True),
    "gnb": (lambda s: GaussianNB(), True),
    "knn_cos": (lambda s: KNeighborsClassifier(n_neighbors=100, weights="uniform", n_jobs=-1), True),
}
FAMILY = {"logreg_poly": "logreg_poly", "sgd_log": "sgd_linear", "lda": "lda",
          "qda": "qda", "gnb": "naive_bayes", "knn_cos": "knn"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(FACTORIES), choices=list(FACTORIES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample", type=int, default=None)
    args = ap.parse_args()

    train, _ = load_raw(); y = get_y(train)
    for m in args.models:
        factory, scale = FACTORIES[m]
        name = f"{m}_s{args.seed}"
        print(f"\n=== {name} ===", flush=True)
        try:
            oof, test_pred, cv_acc, info = run_cv(_proba(factory, scale), seed=args.seed,
                                                  sample=args.sample)
            if args.sample is None:
                save_oof(name, oof, test_pred, y, cv_acc=cv_acc,
                         meta={"family": FAMILY[m], "macro_f1": info["macro_f1"]})
            else:
                print("[run] sample mode — OOF NOT saved")
        except Exception as e:
            print(f"[skip] {name} failed: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()

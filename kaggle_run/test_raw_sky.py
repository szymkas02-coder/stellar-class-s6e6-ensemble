"""Smoke-test: raw_sky feature set runs end-to-end through the trainer (TE-then-drop path).
Local tiny-sample only; verifies the code path, NOT a real OOF."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lightgbm as lgb
from src.trainer import run_cv
from src.config import CAT_COLS

_printed = []

def fit_predict(X_tr, y_tr, X_va, X_te, seed):
    drop = [c for c in CAT_COLS if c in X_tr.columns]
    Xtr = X_tr.drop(columns=drop); Xva = X_va.drop(columns=drop); Xte = X_te.drop(columns=drop)
    if not _printed:
        print("model cols (post-TE, post-drop):", list(Xtr.columns), flush=True)
        _printed.append(1)
    m = lgb.LGBMClassifier(n_estimators=50, num_leaves=31, learning_rate=0.1,
                           n_jobs=2, verbose=-1, random_state=seed)
    m.fit(Xtr, y_tr)
    return m.predict_proba(Xva), m.predict_proba(Xte)

oof, test_pred, cv, info = run_cv(fit_predict, seed=42, feature_set="raw_sky",
                                  sample=8000, verbose=True)
print("SMOKE OK raw_sky cv(8k):", round(cv, 4), "oof", oof.shape, "test", test_pred.shape)

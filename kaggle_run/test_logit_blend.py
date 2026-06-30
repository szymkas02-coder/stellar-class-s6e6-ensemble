"""Does Deotte's LOGIT transform log(p/(1-p)) beat our log(p) in the stacker?
Pure-local matrix re-blend (no training). Tests the shipped-18 under both transforms,
plus the 2 intact new members (ET test file came down truncated -> excluded)."""
import sys, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.cv import get_folds
from src.oof import load_oof
from src.config import N_CLASSES, CV_SEED

train, _ = load_raw(); y = get_y(train)
folds = get_folds(y)

SHIP = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
        'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
        'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
        'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42']

EPS = 1e-15; LOGIT_CLIP = 30.0
def t_logprob(p): return np.log(np.clip(p, 1e-6, 1.0))
def t_logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.clip(np.log(p / (1 - p)), -LOGIT_CLIP, LOGIT_CLIP)

def stack(names, which, tf):
    return np.hstack([tf(load_oof(n)[0 if which=="oof" else 1]) for n in names])

def blend_cv(names, tf, C=0.3):
    X = stack(names, "oof", tf)
    oof = np.zeros((len(y), N_CLASSES))
    for tr, va in folds:
        clf = LogisticRegression(C=C, max_iter=1000, n_jobs=1, solver="lbfgs",
                                 random_state=CV_SEED, class_weight="balanced")
        clf.fit(X[tr], y[tr]); oof[va] = clf.predict_proba(X[va])
    return balanced_accuracy_score(y, oof.argmax(1))

print("=== TRANSFORM A/B on shipped-18 ===", flush=True)
for C in (0.1, 0.3, 1.0):
    a = blend_cv(SHIP, t_logprob, C)
    b = blend_cv(SHIP, t_logit, C)
    print(f"  C={C:<4} log(p)={a:.5f}   logit={b:.5f}   ({b-a:+.5f})", flush=True)

"""Do the 3 new decorrelation models lift the 23-member 0.96987 best?
- cat_rawsky (0.96666): different LEARNER (CatBoost ordered-TE) on the winning basis
- xgb_rawskyfine (0.96837) / xgb_rawskycoarse (0.968): xgb multi-resolution (replicate lgbm win)
Test each add, plus the full xgb-3-resolution set, against the current best."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names, load_oof

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

core = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
anchors = ['lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42',
           'lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42']
best23 = [m for m in core if m in have] + [a for a in anchors if a in have]

cvb, *_ = blend(best23, y)
print(f"[best 23] CV={cvb:.5f}", flush=True)

# correlations of the new models to the pool's closest anchor
for m in ['cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42']:
    if m in have:
        c_lgbm = np.corrcoef(load_oof(m)[0].ravel(), load_oof('lgbm_rawsky_s42')[0].ravel())[0,1]
        c_xgb  = np.corrcoef(load_oof(m)[0].ravel(), load_oof('xgb_raw_s42')[0].ravel())[0,1]
        print(f"[corr] {m}: vs lgbm_rawsky={c_lgbm:.4f}  vs xgb_raw={c_xgb:.4f}", flush=True)

tests = [
    ('+cat_rawsky',                 best23 + ['cat_rawsky_s42']),
    ('+xgb_rawskyfine',             best23 + ['xgb_rawskyfine_s42']),
    ('+xgb_rawskycoarse',           best23 + ['xgb_rawskycoarse_s42']),
    ('+xgb fine+coarse',            best23 + ['xgb_rawskyfine_s42','xgb_rawskycoarse_s42']),
    ('+xgb fine+coarse +rawsky',    best23 + ['xgb_rawskyfine_s42','xgb_rawskycoarse_s42','xgb_rawsky_s42']),
    ('+ALL 3 new',                  best23 + ['cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42']),
    ('+ALL new + xgb_rawsky',       best23 + ['cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42','xgb_rawsky_s42']),
]
best = cvb; best_label = 'best23'
for label, members in tests:
    members = [m for m in members if m in have]
    cv, *_ = blend(members, y)
    flag = ''
    if cv > best: best, best_label = cv, label; flag = ' <-- NEW BEST'
    print(f"[{label}] CV={cv:.5f}  ({cv-cvb:+.5f})  [{len(members)}]{flag}", flush=True)
print(f"[SUMMARY] best23={cvb:.5f}  winner={best_label} {best:.5f}", flush=True)

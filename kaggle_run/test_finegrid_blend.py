"""SURPRISE: lgbm_rawskyfine (solo 0.96873, flat as single) LIFTS the blend +0.00017 -> 0.96981.
Different grid granularity = different ERRORS = blend diversity even at equal solo acc. Confirm +
test stacking fine+coarse, and whether dropping the now-redundant lgbm_rawsky_s42 changes anything."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names, load_oof

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
anchors = ['lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42']
best21 = [m for m in base if m in have] + [a for a in anchors if a in have]

cvb, *_ = blend(best21, y)
print(f"[best 21] CV={cvb:.5f}", flush=True)

# corr: is rawskyfine really more decorrelated from rawsky than its solo acc suggests?
f = load_oof('lgbm_rawskyfine_s42')[0].ravel()
print(f"[corr] rawskyfine vs rawsky = {np.corrcoef(f, load_oof('lgbm_rawsky_s42')[0].ravel())[0,1]:.4f}", flush=True)

tests = [
    ('+fine (22)',            best21 + ['lgbm_rawskyfine_s42']),
    ('+fine +coarse (23)',    best21 + ['lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42']),
    ('+fine, drop rawsky_s42',[m for m in best21 if m!='lgbm_rawsky_s42'] + ['lgbm_rawskyfine_s42']),
    ('+fine +coarse +bag',    best21 + ['lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42','lgbm_rawsky_bag']),
]
results = {}
for label, members in tests:
    members = [m for m in members if m in have]
    cv, *_ = blend(members, y)
    results[label] = cv
    print(f"[{label}] CV={cv:.5f}  ({cv-cvb:+.5f})  [{len(members)} models]", flush=True)
print(f"[SUMMARY] best21={cvb:.5f} best_new={max(results.values()):.5f}", flush=True)

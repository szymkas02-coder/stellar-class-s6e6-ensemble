"""Does realmlp_rawsky (0.96195) lift the new 26-member 0.97000 best?
It's WEAK solo but a NET = most decorrelated family. Per the 'jointly additive' lesson, test it
alone and alongside the existing realmlp_s42 net."""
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
           'lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42',
           'cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42']
best26 = [m for m in core if m in have] + [a for a in anchors if a in have]

cvb, *_ = blend(best26, y)
print(f"[best 26] CV={cvb:.5f}", flush=True)

r = load_oof('realmlp_rawsky_s42')[0].ravel()
for m in ['realmlp_s42','lgbm_rawsky_s42','mlp_s42']:
    if m in have:
        print(f"[corr] realmlp_rawsky vs {m} = {np.corrcoef(r, load_oof(m)[0].ravel())[0,1]:.4f}", flush=True)

for label, members in [
    ('+realmlp_rawsky (27)', best26 + ['realmlp_rawsky_s42']),
]:
    members = [m for m in members if m in have]
    cv, *_ = blend(members, y)
    print(f"[{label}] CV={cv:.5f}  ({cv-cvb:+.5f})  [{len(members)}]", flush=True)
print(f"[SUMMARY] best26={cvb:.5f}", flush=True)

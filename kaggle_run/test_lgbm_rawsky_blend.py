"""lgbm_rawsky=0.96874 is the NEW strongest single (beats lgbm_raw 0.96837). It's a BETTER anchor,
so unlike xgb_rawsky (flat) it should LIFT the blend. Test add + swap into the 20-member best."""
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
anchors = [a for a in ['lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42'] if a in have]
best20 = [m for m in base if m in have] + anchors

cvb, *_ = blend(best20, y)
print(f"[best 20] CV={cvb:.5f}", flush=True)

lr = load_oof('lgbm_rawsky_s42')[0].ravel()
for m in ['lgbm_raw_s42','lgbm_rich_s42','xgb_rawsky_s42']:
    if m in have:
        print(f"[corr] lgbm_rawsky vs {m} = {np.corrcoef(lr, load_oof(m)[0].ravel())[0,1]:.4f}", flush=True)

# add lgbm_rawsky; swap it in for lgbm_raw; add both rawsky models
tests = [
    ('+lgbm_rawsky (21)',          best20 + ['lgbm_rawsky_s42']),
    ('swap lgbm_raw->lgbm_rawsky', [m for m in best20 if m != 'lgbm_raw_s42'] + ['lgbm_rawsky_s42']),
]
if 'xgb_rawsky_s42' in have:
    tests.append(('+lgbm_rawsky +xgb_rawsky (22)', best20 + ['lgbm_rawsky_s42','xgb_rawsky_s42']))
for label, members in tests:
    cv, *_ = blend(members, y)
    print(f"[{label}] CV={cv:.5f}  ({cv-cvb:+.5f})", flush=True)
print(f"[SUMMARY] best20={cvb:.5f}", flush=True)

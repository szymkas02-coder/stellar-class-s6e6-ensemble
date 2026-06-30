"""ISOLATION RESULT: does raw+sky_cell-only (no colour/z math) lift the 20-member best blend?
xgb_rawsky=0.96801 BEATS xgb_rich (0.96725) — strong evidence the sky-cell TE is the signal,
the colour/interaction eng is dead weight. Test if it's additive to the blend."""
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

# correlation of xgb_rawsky to the raw/rich anchors
xr = load_oof('xgb_rawsky_s42')[0].ravel()
for m in ['xgb_raw_s42','lgbm_raw_s42','lgbm_rich_s42']:
    if m in have:
        print(f"[corr] xgb_rawsky vs {m} = {np.corrcoef(xr, load_oof(m)[0].ravel())[0,1]:.4f}", flush=True)

# does xgb_rawsky lift the blend? (and if lgbm_rawsky has landed, test both)
candidates = [c for c in ['xgb_rawsky_s42','lgbm_rawsky_s42'] if c in have]
for c in candidates:
    cv, *_ = blend(best20 + [c], y)
    print(f"[+{c}] CV={cv:.5f}  ({cv-cvb:+.5f})", flush=True)
if len(candidates) == 2:
    cv, *_ = blend(best20 + candidates, y)
    print(f"[+both rawsky] CV={cv:.5f}  ({cv-cvb:+.5f})", flush=True)
print(f"[SUMMARY] best20={cvb:.5f}", flush=True)

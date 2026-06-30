"""Does lgbm_raw_s42 (0.96837, new strongest single) lift the current best 18-member blend?
It BEATS the lgbm_rich anchor (0.96822) — per the headline rule a stronger anchor should lift
even when correlated. Test it; also report its correlation to the pool."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names, load_oof

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

base17 = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
          'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
base17 = [m for m in base17 if m in have]
best = base17 + ['lgbm_rich_s42']      # current best 0.96935

cvb, *_ = blend(best, y)
print(f"[best 18] CV={cvb:.5f}", flush=True)

# correlation of lgbm_raw to the strong anchors already in the blend
raw = load_oof('lgbm_raw_s42')[0].ravel()
for m in ['lgbm_rich_s42','lgbm_s1','xgb_s1','xgb_raw_s42']:
    if m in have:
        c = np.corrcoef(raw, load_oof(m)[0].ravel())[0,1]
        print(f"[corr] lgbm_raw vs {m} = {c:.4f}", flush=True)

# add lgbm_raw to the blend, and also test SWAPPING it in for the lgbm_rich anchor
for label, members in [
    ('+lgbm_raw (19)',           best + ['lgbm_raw_s42']),
    ('swap lgbm_rich->lgbm_raw',  base17 + ['lgbm_raw_s42']),
    ('+lgbm_raw +xgb_raw (20)',  best + ['lgbm_raw_s42','xgb_raw_s42'] if 'xgb_raw_s42' in have else best + ['lgbm_raw_s42']),
]:
    cv, *_ = blend(members, y)
    print(f"[{label}] CV={cv:.5f}  ({cv-cvb:+.5f})", flush=True)

print(f"[SUMMARY] base18={cvb:.5f}", flush=True)

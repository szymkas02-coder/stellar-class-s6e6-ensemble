import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names
import numpy as np
from src.oof import load_oof
train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())
base17 = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
          'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
base17 = [m for m in base17 if m in have]
best = base17 + ['lgbm_rich_s42']   # current best 0.96935
cvb,*_ = blend(best, y); print(f"[best 18] = {cvb:.5f}", flush=True)
# add the two new strong anchors, individually then together
for m in ['xgb_richheavy_s42','lgbm_heavy_s42']:
    if m in have:
        cv,*_ = blend(best+[m], y); print(f"[+{m}] {cv:.5f} ({cv-cvb:+.5f})", flush=True)
# both new anchors together on top
adds = [m for m in ['xgb_richheavy_s42','lgbm_heavy_s42'] if m in have]
cv2,*_ = blend(best+adds, y); print(f"[+both new] {cv2:.5f} ({cv2-cvb:+.5f})", flush=True)
# corr of xgb_richheavy vs lgbm_rich (different family — maybe less correlated?)
c = np.corrcoef(load_oof('xgb_richheavy_s42')[0].ravel(), load_oof('lgbm_rich_s42')[0].ravel())[0,1]
print(f"[corr] xgb_richheavy vs lgbm_rich = {c:.4f}", flush=True)
print(f"[SUMMARY] best={cvb:.5f} +both_new={cv2:.5f}", flush=True)

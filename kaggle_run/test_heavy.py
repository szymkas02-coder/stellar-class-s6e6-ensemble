import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names
train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())
# current best = 17-strong + lgbm_rich (0.96935). Test adding xgb_heavy on top, and swapping.
base17 = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
          'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
base17 = [m for m in base17 if m in have]
best = base17 + ['lgbm_rich_s42']
cv_best, *_ = blend(best, y); print(f"[best-so-far] 17+lgbm_rich = {cv_best:.5f}", flush=True)
cv1, *_ = blend(best+['xgb_heavy_s42'], y); print(f"[delta] +xgb_heavy: {cv1-cv_best:+.5f}  -> {cv1:.5f}", flush=True)
# also: replace plain xgb_s42/xgb_s1 with xgb_heavy (stronger anchor swap)
swap = [m for m in best if m not in ('xgb_s42',)] + ['xgb_heavy_s42']
cv2, *_ = blend(swap, y); print(f"[swap xgb_s42->xgb_heavy] {cv2:.5f} ({cv2-cv_best:+.5f})", flush=True)
print(f"[SUMMARY] best={cv_best:.5f}  +xgb_heavy={cv1:.5f}  swap={cv2:.5f}", flush=True)

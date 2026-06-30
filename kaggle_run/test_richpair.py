import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names
train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())
weak = {"gnb_s42","qda_s42","lda_s42","sgd_log_s42","knn_cos_s42","logreg_poly_s42",
        "tabnet_s1","et_s1","et_s42","logreg_s42","knn_s42","xgb_mags_s42","lgbm_col_s42",
        "cat_s1","lgbm_dart_s42","xgb_dart_s42"}
rich = {"xgb_rich_s42","lgbm_rich_s42"}
baseline = sorted(n for n in have if n not in weak and n not in rich)
print(f"[baseline] {len(baseline)} models: {baseline}", flush=True)
cv_b, *_ = blend(baseline, y)
# add rich one at a time, then both
cv_x, *_ = blend(baseline+["xgb_rich_s42"], y); print(f"[delta] +xgb_rich: {cv_x-cv_b:+.5f}", flush=True)
cv_l, *_ = blend(baseline+["lgbm_rich_s42"], y); print(f"[delta] +lgbm_rich: {cv_l-cv_b:+.5f}", flush=True)
both = baseline + sorted(rich & have)
cv2, *_ = blend(both, y)
print(f"[SUMMARY] baseline={cv_b:.5f}  +xgb_rich={cv_x:.5f}  +lgbm_rich={cv_l:.5f}  +BOTH={cv2:.5f}", flush=True)
print(f"[SUMMARY] best-so-far was 0.96912 (xgb_rich alone on 17-strong); BOTH delta={cv2-cv_b:+.5f}", flush=True)

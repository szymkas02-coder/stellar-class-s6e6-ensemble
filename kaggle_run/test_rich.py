import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names
train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())
weak = {"gnb_s42","qda_s42","lda_s42","sgd_log_s42","knn_cos_s42","logreg_poly_s42",
        "tabnet_s1","et_s1","et_s42","logreg_s42","knn_s42","xgb_mags_s42","lgbm_col_s42"}
baseline = sorted(n for n in have if n not in weak and "rich" not in n and n!="cat_s1")
print(f"[baseline] {len(baseline)} models", flush=True)
cv_b, *_ = blend(baseline, y)
for add in ["xgb_rich_s42","cat_s1"]:
    if add in have:
        cv, *_ = blend(baseline+[add], y)
        print(f"[delta] +{add}: {cv-cv_b:+.5f}", flush=True)
# both rich + cat_s1
extra = [a for a in ["xgb_rich_s42","cat_s1"] if a in have]
cv2, *_ = blend(baseline+extra, y)
print(f"[SUMMARY] baseline={cv_b:.5f}  +{extra}={cv2:.5f}  delta={cv2-cv_b:+.5f}", flush=True)

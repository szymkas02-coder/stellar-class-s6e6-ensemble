"""Ad-hoc: does adding the feature-variant models lift the honest nested-CV blend?
Compares the 18-strong baseline vs baseline + the new feature-variant OOFs.
Run unbounded in background (each blend ~3.6 min on full data)."""
import sys, os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

# The 18-strong baseline (LEARNINGS: drop weak generative/linear + et + tabnet_s1).
weak = {"gnb_s42","qda_s42","lda_s42","sgd_log_s42","knn_cos_s42",
        "logreg_poly_s42","tabnet_s1","et_s1","et_s42","logreg_s42","knn_s42"}
variants = {"xgb_mags_s42","lgbm_col_s42"}
baseline = sorted(n for n in have if n not in weak and n not in variants)

print(f"[baseline] {len(baseline)} models: {baseline}", flush=True)
print("\n=== BASELINE (no variants) ===", flush=True)
cv_base, *_ = blend(baseline, y)

for v in sorted(variants & have):
    print(f"\n=== BASELINE + {v} ===", flush=True)
    cv, *_ = blend(baseline + [v], y)
    print(f"[delta] +{v}: {cv - cv_base:+.5f}", flush=True)

both = baseline + sorted(variants & have)
print(f"\n=== BASELINE + BOTH variants ===", flush=True)
cv_both, *_ = blend(both, y)
print(f"[delta] +both: {cv_both - cv_base:+.5f}", flush=True)
print(f"\n[SUMMARY] baseline={cv_base:.5f}  +both={cv_both:.5f}  delta={cv_both-cv_base:+.5f}", flush=True)

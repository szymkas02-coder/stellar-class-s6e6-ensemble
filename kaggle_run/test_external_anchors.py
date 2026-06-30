"""Focused, interpretable cross-check of the subset search: does a CURATED set of the
strongest DECORRELATED externals (deduplicated against Deotte) beat shipped-30?

Ladder, honest full-data nested-CV balanced acc:
  A  shipped-30 (ours)
  B  + 3 best external realmlp/xgb (fa_realmlp5, fa_xgb3, fa_yekenot_realmlp)  [strictly-stronger anchors]
  C  + Deotte strong-3 (dt_realmlp2/0, dt_lgbm5)
  D  + diverse external families (cuml RF, FLAML, knn-density cat, ft-transformer, tabicl)
  E  B+C+D combined (curated, deduped)

Run: python kaggle_run/test_external_anchors.py
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

shipped = [m for m in
    ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','realmlp_s42',
     'rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42',
     'lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42',
     'cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42','cat_rawsky2_s42',
     'lgbm_rawsky2w_s42','lgbm_rawskyw_s42','xgb_rawskyw_s42','xgb_rawsky2coarsew_s42',
     'mlp_rawsky2w_s42','mlp_rawskyw_s42'] if m in have]

# strongest external anchors (NOT Deotte dups): fachri's own realmlp5/xgb3/yekenot all > 0.9689
ext_strong = [m for m in ['fa_realmlp5','fa_xgb3','fa_yekenot_realmlp'] if m in have]
dt_strong  = [m for m in ['dt_realmlp2','dt_realmlp0','dt_lgbm5'] if m in have]
# diverse families for DECORRELATION (different learners/feature pipelines than ours)
ext_div = [m for m in ['fa_local_exp63_cuml_rf_sky_depth22','fa_omid_flaml',
                       'fa_local_exp215_cat_knn_density','fa_local_fttransformer_lite',
                       'fa_tabicl2','fa_lz_placeholder','lz_lgb_midnight','lz_xgb_midnight'] if m in have]

def run(tag, names):
    names = list(dict.fromkeys(n for n in names if n in have))  # dedupe, keep order
    print(f"\n===== {tag}  ({len(names)} members) =====", flush=True)
    cv, *_ = blend(names, y)
    return tag, len(names), cv

res = []
res.append(run("A: shipped-30", shipped))
res.append(run("B: + fachri strong-3 (realmlp5/xgb3/yekenot)", shipped + ext_strong))
res.append(run("C: B + Deotte strong-3", shipped + ext_strong + dt_strong))
res.append(run("D: C + diverse ext families", shipped + ext_strong + dt_strong + ext_div))

print("\n===== SUMMARY (balanced-acc nested CV) =====")
for tag, n, cv in sorted(res, key=lambda r: -r[2]):
    print(f"  {cv:.5f}  [{n:2d}]  {tag}")

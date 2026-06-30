"""Combined-pool blend test: shipped-30 + Deotte strong + lzsecurity + (fachri picks).

The cure for the saturated blend is decorrelated-AND-strong external OOFs. This scores,
on honest full-data nested CV (balanced acc), a ladder of additions so we can see exactly
which external pool moves the ceiling and by how much.

Run: python kaggle_run/test_public_blend.py
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','realmlp_s42',
        'rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42',
        'lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42',
        'cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42','cat_rawsky2_s42',
        'lgbm_rawsky2w_s42','lgbm_rawskyw_s42','xgb_rawskyw_s42','xgb_rawsky2coarsew_s42',
        'mlp_rawsky2w_s42','mlp_rawskyw_s42']
shipped = [m for m in base if m in have]

dt_strong = [m for m in ['dt_realmlp2','dt_realmlp0','dt_lgbm5'] if m in have]
dt_all    = [m for m in ['dt_realmlp2','dt_realmlp0','dt_lgbm5','dt_tabm0','dt_tabm1','dt_xgb6'] if m in have]
lz        = [m for m in ['lz_lgb_midnight','lz_xgb_midnight','lz_cat_midnight'] if m in have]
# fachri picks: filled in once that pool is imported (look for fa_* names)
fa        = sorted(m for m in have if m.startswith('fa_'))

def run(tag, names):
    names = [n for n in names if n in have]
    print(f"\n===== {tag}  ({len(names)} members) =====", flush=True)
    cv, *_ = blend(names, y)
    return tag, len(names), cv

results = []
results.append(run("A: shipped-30 (ours only)", shipped))
results.append(run("B: + Deotte strong-3", shipped + dt_strong))
results.append(run("C: + Deotte all-6", shipped + dt_all))
results.append(run("D: + Deotte strong-3 + lzsecurity-3", shipped + dt_strong + lz))
results.append(run("E: + Deotte all-6 + lzsecurity-3", shipped + dt_all + lz))
if fa:
    results.append(run("F: + Deotte all-6 + lzsecurity-3 + fachri", shipped + dt_all + lz + fa))
    results.append(run("G: EVERYTHING (shipped + all external)", shipped + dt_all + lz + fa))

print("\n===== SUMMARY (balanced-acc nested CV) =====")
for tag, n, cv in sorted(results, key=lambda r: -r[2]):
    print(f"  {cv:.5f}  [{n:2d}]  {tag}")

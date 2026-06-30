"""Re-blend after importing the 4 new Deotte members (dt_xgb0/xgb1/cat0/cat3).

Goal 1: does adding them to the shipped-18 reach ~Deotte's 0.97101?
Goal 2: can the full strong pool beat it?
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

ship18 = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
          'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
          'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
          'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42']
new4 = ['dt_xgb0', 'dt_xgb1', 'dt_cat0', 'dt_cat3']
new4 = [m for m in new4 if m in have]
print(f"new members present: {new4}", flush=True)

runs = {
    "shipped-18 (baseline)": ship18,
    "shipped-18 + new4": ship18 + new4,
}
results = {}
for tag, members in runs.items():
    members = [m for m in members if m in have]
    print(f"\n===== {tag}: {len(members)} members =====", flush=True)
    cv, *_ = blend(members, y)
    results[tag] = cv

print("\n===== SUMMARY =====", flush=True)
for tag, cv in sorted(results.items(), key=lambda kv: -kv[1]):
    print(f"  {cv:.5f}  {tag}", flush=True)

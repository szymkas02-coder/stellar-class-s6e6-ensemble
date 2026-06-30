import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend, make_submission
from src.oof import list_oof_names
train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())
# 🟢 CURRENT BEST (2026-06-28): imported the 4 MISSING Deotte stacker members (dt_xgb0/xgb1/cat0/cat3 —
# the ones that explain his +0.0009; xgb3 rejected as row-misaligned). Adding them to the lean-18 lifts
# the blend 0.97011 -> 0.97031 (+0.00020, a clean structured gain, confusion matrix improved all 3 classes).
# This is the 22-member set. (See LEARNINGS 2026-06-28; the gap to Deotte was POOL COMPOSITION.)
# 12 external + 6 ours + 4 new Deotte GBDTs.
members = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
           'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
           'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
           'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42',
           'dt_xgb0', 'dt_xgb1', 'dt_cat0', 'dt_cat3']
missing = [m for m in members if m not in have]
assert not missing, f"[sub] MISSING from pool: {missing}"
print(f"[sub] {len(members)} members", flush=True)
cv, full, _, _, X_test = blend(members, y)
make_submission(full, X_test, out_path=os.path.join(ROOT, "subs", "submission.csv"))
print(f"[sub] wrote submission.csv at blend CV={cv:.5f}", flush=True)

"""Quick targeted blends with the new dt_ members in the pool (each ~30s)."""
import sys, os, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = sorted(list_oof_names())

# per-member single-model balanced acc from sidecars (fallback: compute via argmax)
def solo_bacc(name):
    p = os.path.join(ROOT, "oof", f"_{name}.json")
    if os.path.exists(p):
        j = json.load(open(p))
        for k in ("cv_bacc", "bal_acc", "balanced_acc"):
            if k in j: return j[k]
    from sklearn.metrics import balanced_accuracy_score
    from src.oof import load_oof
    oof, _ = load_oof(name)
    return balanced_accuracy_score(y, oof.argmax(1))

ship18 = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
          'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
          'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
          'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42']
new4 = [m for m in ['dt_xgb0', 'dt_xgb1', 'dt_cat0', 'dt_cat3'] if m in have]

# de-dup fa<->dt pairs: keep dt_ version when both present
DUP = {'fa_realmlp2_v10':'dt_realmlp2','fa_realmlp0_v12':'dt_realmlp0','fa_lgbm5_v1':'dt_lgbm5',
       'fa_xgb6_v1':'dt_xgb6','fa_tabm1_v1':'dt_tabm1'}

# pool: all externals with solo bacc >= 0.965 (strong), de-duped
scores = {n: solo_bacc(n) for n in have}
strong = [n for n in have if scores[n] >= 0.965]
strong_dedup = [n for n in strong if n not in DUP]

runs = {
    "ship18+new4": ship18 + new4,
    "strong>=.965 dedup": strong_dedup,
    "strong>=.965 dedup +new4": sorted(set(strong_dedup) | set(new4)),
}
results = {}
for tag, members in runs.items():
    members = sorted(set(m for m in members if m in have))
    cv, *_ = blend(members, y)
    results[tag] = (cv, len(members))

print("\n===== SUMMARY =====", flush=True)
for tag, (cv, n) in sorted(results.items(), key=lambda kv: -kv[1][0]):
    print(f"  {cv:.5f}  [{n:3d}]  {tag}", flush=True)

"""Does any of the 3 overnight b3 members lift the shipped 18-blend?
Baseline = the shipped 18 (write_best_sub.py). Test adding deep-cat / deep-MLP-bag / deep-ET
individually and in combination. Keep ONLY if balanced-CV rises above the shipped 0.97011.
Pure-matrix nested-CV blend (no training) — ~minutes, single core."""
import sys, os, itertools
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

SHIP = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
        'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
        'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
        'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42']

NEW = ['cat_rawsky3deep_s42', 'mlp_rawsky3wDEEP_s42', 'deep_et_rawsky3w_s42']
for m in SHIP + NEW:
    assert m in have, f"MISSING: {m}"

def run(tag, members):
    cv, *_ = blend(members, y)
    print(f"\n>>> {tag:32s} ({len(members)} members)  BALANCED CV = {cv:.5f}\n" + "="*70)
    return cv

base = run("BASELINE shipped-18", SHIP)
results = {"shipped-18": base}
# each new member individually
for m in NEW:
    results[f"+{m}"] = run(f"+{m}", SHIP + [m])
# all three
results["+all3"] = run("+all3", SHIP + NEW)
# best pairs (MLP is the decorrelated bet; pair it with each)
results["+mlp+cat"] = run("+mlp+cat", SHIP + ['mlp_rawsky3wDEEP_s42', 'cat_rawsky3deep_s42'])
results["+mlp+et"] = run("+mlp+et", SHIP + ['mlp_rawsky3wDEEP_s42', 'deep_et_rawsky3w_s42'])

print("\n\n================ SUMMARY (vs shipped-18 baseline) ================")
for k, v in sorted(results.items(), key=lambda kv: -kv[1]):
    delta = v - base
    flag = "  <-- LIFTS" if delta > 1e-5 else ("  (flat)" if abs(delta) <= 1e-5 else "")
    print(f"  {k:24s} {v:.5f}  ({delta:+.5f}){flag}")

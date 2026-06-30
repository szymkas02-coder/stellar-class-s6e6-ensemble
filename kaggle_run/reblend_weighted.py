"""Re-blend comparison after the first 6 WEIGHTED models landed (2026-06-25).

Compares, on the honest full-data nested-CV balanced-acc blend():
  A) the currently-shipped 28-member set (all UNWEIGHTED OOF) — reproduce the 0.96861 baseline
  B) A + the 6 weighted models appended (does extra weighted signal help on top?)
  C) weighted-SWAP: replace each unweighted twin with its weighted version where one exists,
     keep all the decorrelated unweighted members (nets/classical) that have no weighted twin yet

Run: python kaggle_run/reblend_weighted.py
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

# --- the currently-shipped baseline (all unweighted) ---
base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
anchors_unw = ['lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42',
               'lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42','cat_rawsky_s42',
               'xgb_rawskyfine_s42','xgb_rawskycoarse_s42','xgb_rawsky2coarse_s42','cat_rawsky2_s42']
shipped = [m for m in base + anchors_unw if m in have]

weighted = [w for w in ['lgbm_rawsky2w_s42','lgbm_rawskyw_s42','xgb_rawskyw_s42',
                        'xgb_rawsky2coarsew_s42','mlp_rawsky2w_s42','mlp_rawskyw_s42'] if w in have]

# C) weighted-swap: drop unweighted twins that now have a weighted version, add the weighted ones.
# twins map: weighted name -> the unweighted member(s) it supersedes in the shipped list
swap_out = {
    'lgbm_rawskyw_s42':       ['lgbm_rawsky_s42'],
    'lgbm_rawsky2w_s42':      [],                      # rawsky2 lgbm wasn't in shipped (only its coarse twin via xgb)
    'xgb_rawskyw_s42':        [],                      # xgb_rawsky not in shipped
    'xgb_rawsky2coarsew_s42': ['xgb_rawsky2coarse_s42'],
    'mlp_rawskyw_s42':        ['mlp_s42'],             # weighted MLP supersedes the unweighted MLP seed
    'mlp_rawsky2w_s42':       ['mlp_s1'],              # 2nd weighted MLP supersedes the 2nd unweighted MLP seed
}
drop = set(x for xs in swap_out.values() for x in xs)
swapped = [m for m in shipped if m not in drop] + weighted

def run(tag, names):
    names = [n for n in names if n in have]
    print(f"\n===== {tag}  ({len(names)} members) =====", flush=True)
    cv, *_ = blend(names, y)
    return tag, len(names), cv

results = []
results.append(run("A: shipped-28 (all unweighted)", shipped))
results.append(run("B: shipped-28 + 6 weighted appended", shipped + weighted))
results.append(run("C: weighted-SWAP (twins replaced)", swapped))

print("\n===== SUMMARY (balanced-acc nested CV) =====")
for tag, n, cv in results:
    print(f"  {cv:.5f}  [{n:2d}]  {tag}")

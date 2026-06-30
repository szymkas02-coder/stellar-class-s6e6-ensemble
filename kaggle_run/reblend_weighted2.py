"""Full weighted-SWAP re-blend after 9 MORE weighted models landed (2026-06-25 PM).

Now have 17 weighted twins (9 new GBDTs + nets + the 4 wired nets). Compare on the honest
full-data nested-CV balanced-acc blend():
  A) currently-shipped 30-member set (= blend C, BAL-CV 0.96873) — reproduce baseline
  B) FULL weighted-SWAP: replace every unweighted member with its weighted twin where one exists
  C) B but ALSO append the weighted twins that have no unweighted member in the set (extra anchors)
  D) leanest strong-anchor variant: drop weak/duplicate weighted nets, keep best GBDT anchors

Run: python kaggle_run/reblend_weighted2.py
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

# --- shipped blend C (30 members) ---
base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','realmlp_s42',
        'rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
anchors = ['lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawskyfine_s42',
           'lgbm_rawskycoarse_s42','cat_rawsky_s42','xgb_rawskyfine_s42',
           'xgb_rawskycoarse_s42','cat_rawsky2_s42']
weighted_in = ['lgbm_rawsky2w_s42','lgbm_rawskyw_s42','xgb_rawskyw_s42',
               'xgb_rawsky2coarsew_s42','mlp_rawsky2w_s42','mlp_rawskyw_s42']
shipped = [m for m in base + anchors + weighted_in if m in have]

# --- twin map: unweighted member -> its weighted replacement (only where the twin exists) ---
twin = {
    'lgbm_rawskyfine_s42':   'lgbm_rawskyfinew_s42',
    'lgbm_rawskycoarse_s42': 'lgbm_rawskycoarsew_s42',
    'cat_rawsky2_s42':       'cat_rawsky2w_s42',
    'lgbm_raw_s42':          None,   # weighted lgbm_raw is in-flight (w-lgbm-raw); not yet here
    'ftt_s42':               'ftt_rawsky2w_s42',   # supersede weak unweighted net with weighted one
    'tabm_s42':              'tabm_rawsky2w_s42',
    'tabm_s1':               'tabm_rawskyw_s42',
}
# (lgbm_rich, xgb_raw, cat_rawsky, xgb_rawskyfine/coarse have NO weighted twin yet -> stay unweighted)

def apply_swap(members, mapping):
    out = []
    for m in members:
        repl = mapping.get(m, m)
        if repl is None:        # twin in-flight -> keep the unweighted for now
            repl = m
        if repl not in out:
            out.append(repl)
    return out

# B) full swap on the shipped set
swapped = apply_swap(shipped, twin)

# C) B + the unused weighted twins (extra anchors w/ no unweighted member in set)
extra_w = [w for w in ['lgbm_rawsky2finew_s42','cnn1d_rawsky2w_s42'] if w in have]
swapped_plus = swapped + [w for w in extra_w if w not in swapped]

def run(tag, names):
    names = [n for n in names if n in have]
    print(f"\n===== {tag}  ({len(names)} members) =====", flush=True)
    cv, *_ = blend(names, y)
    return tag, len(names), cv

results = []
results.append(run("A: shipped blend C (baseline)", shipped))
results.append(run("B: FULL weighted-SWAP", swapped))
results.append(run("C: B + extra weighted anchors", swapped_plus))

print("\n===== SUMMARY (balanced-acc nested CV) =====")
for tag, n, cv in sorted(results, key=lambda r: -r[2]):
    print(f"  {cv:.5f}  [{n:2d}]  {tag}")

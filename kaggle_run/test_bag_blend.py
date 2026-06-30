"""lgbm_rawsky_bag (3-seed) = 0.96893, the new strongest single. Does it lift the 21-member 0.96964?
Test: swap lgbm_rawsky->bag, and add-bag. Also test the grid variants (expected flat/redundant)."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
anchors = ['lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42']
best21 = [m for m in base if m in have] + [a for a in anchors if a in have]

cvb, *_ = blend(best21, y)
print(f"[best 21] CV={cvb:.5f}", flush=True)

tests = [
    ('swap lgbm_rawsky->bag', [m for m in best21 if m != 'lgbm_rawsky_s42'] + ['lgbm_rawsky_bag']),
    ('+lgbm_rawsky_bag (22)',  best21 + ['lgbm_rawsky_bag']),
    ('+rawskyfine',            best21 + ['lgbm_rawskyfine_s42']),
    ('+rawskycoarse',          best21 + ['lgbm_rawskycoarse_s42']),
]
for label, members in tests:
    members = [m for m in members if m in have]
    cv, *_ = blend(members, y)
    print(f"[{label}] CV={cv:.5f}  ({cv-cvb:+.5f})", flush=True)
print(f"[SUMMARY] best21={cvb:.5f}", flush=True)

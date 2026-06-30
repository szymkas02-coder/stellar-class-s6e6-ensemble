"""Test whether the rawsky2 feature-eng push lifts the blend past 0.97000.
Baseline = the 26-member winning set. Then add the new rawsky2 OOFs incrementally + jointly.
Honest nested-CV blend() each time (the hard-rule arbiter)."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

# the current 26-member winning blend (= 17-strong core + 9 anchors), CV 0.97000
base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42',
        'lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42',
        'lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42',
        'cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42']
base = [m for m in base if m in have]

new = ['lgbm_rawsky2_s42','xgb_rawsky2_s42','xgb_rawsky2coarse_s42','lgbm_rawsky2fine_s42',
       'gandalf_rawsky2_s42']
new = [m for m in new if m in have]

def run(tag, members):
    cv = blend(members, y)[0]
    print(f"[{tag:42s}] {len(members):2d} members  CV={cv:.5f}", flush=True)
    return cv

print(f"have {len(base)} base members; new rawsky2 OOFs present: {new}", flush=True)
b = run("baseline 26 (winning 0.97000)", base)

# each new model alone on top of the baseline
for m in new:
    run(f"+ {m}", base + [m])

# the two strongest new anchors together
run("+ lgbm_rawsky2 + xgb_rawsky2coarse", base + ['lgbm_rawsky2_s42','xgb_rawsky2coarse_s42'])

# all GBDT rawsky2 (drop the weak gandalf)
gbdt_new = [m for m in new if m != 'gandalf_rawsky2_s42']
run("+ all 4 rawsky2 GBDTs", base + gbdt_new)

# everything incl gandalf
run("+ all 5 rawsky2 (incl gandalf)", base + new)

print(f"\nbaseline was {b:.5f} (bar to beat = 0.97000)", flush=True)

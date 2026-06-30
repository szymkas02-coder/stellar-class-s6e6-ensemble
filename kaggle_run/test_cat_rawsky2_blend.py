"""Does cat_rawsky2 (NEW #1 single, 0.96968) lift the shipped 0.97040 blend?
cat_rawsky2 is a DIFFERENT LEARNER (CatBoost native ordered-TE of the artifact cats) on the
rawsky2 basis — may add as a decorrelated body the way cat_rawsky earned its seat. AND it's the
strongest single in the project now, so per the headline rule a better anchor can lift even at high corr.
Honest nested-CV blend() each time (the hard-rule arbiter). Bar to beat = 0.97040."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

# the SHIPPED 27-member winning blend = 26-strong + xgb_rawsky2coarse, CV 0.97040
base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42',
        'lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42',
        'lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42',
        'cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42',
        'xgb_rawsky2coarse_s42']
base = [m for m in base if m in have]
new = 'cat_rawsky2_s42'
assert new in have, "cat_rawsky2 OOF missing"

def run(tag, members):
    cv = blend(members, y)[0]
    print(f"[{tag:46s}] {len(members):2d} members  CV={cv:.5f}", flush=True)
    return cv

b = run("baseline 27 (shipped 0.97040)", base)
run("+ cat_rawsky2 (add)", base + [new])

# swap the existing cat_rawsky (weaker, 0.96666) for the new cat_rawsky2 (0.96968)
swap = [m for m in base if m != 'cat_rawsky_s42'] + [new]
run("swap cat_rawsky -> cat_rawsky2", swap)

# also test it replacing the rawsky2 anchor (both share the rawsky2 basis)
swap2 = [m for m in base if m != 'xgb_rawsky2coarse_s42'] + [new]
run("swap xgb_rawsky2coarse -> cat_rawsky2", swap2)

print(f"\nbaseline was {b:.5f} (bar to beat = 0.97040)", flush=True)

"""METRIC-CORRECTION re-baseline: re-derive the blend on BALANCED accuracy (the real metric).

The existing OOF were all trained UNWEIGHTED (we optimised plain accuracy by mistake), and the
old blend() used an unweighted logreg. blend() now uses class_weight='balanced' + reports balanced
accuracy. This script re-scores the curated member lists on the corrected metric so we can ship a
correct interim submission from EXISTING OOF (before the weighted-retrain wave lands).

We test:
  (1) the old 27-member shipped list (was best on plain acc) — now on balanced acc
  (2) + cat_rawsky2 (the new #1 single + biggest plain-acc blend lift)
  (3) swap cat_rawsky -> cat_rawsky2
Whichever scores highest BALANCED-acc on full nested-CV is the corrected submission.
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend, make_submission
from src.oof import list_oof_names

train, _ = load_raw(); y = get_y(train)
have = set(list_oof_names())

base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42',
        'lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawsky_s42',
        'lgbm_rawskyfine_s42','lgbm_rawskycoarse_s42',
        'cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42',
        'xgb_rawsky2coarse_s42']
base = [m for m in base if m in have]

cands = {
    'old-27 (plain-acc winner)': base,
    '+ cat_rawsky2': base + ['cat_rawsky2_s42'],
    'swap cat_rawsky->cat_rawsky2': [m for m in base if m != 'cat_rawsky_s42'] + ['cat_rawsky2_s42'],
}

results = {}
for tag, members in cands.items():
    members = [m for m in members if m in have]
    cv = blend(members, y)[0]
    results[tag] = (cv, members)
    print(f"\n===> [{tag}] {len(members)} members  BALANCED-CV={cv:.5f}\n", flush=True)

best_tag = max(results, key=lambda t: results[t][0])
best_cv, best_members = results[best_tag]
print(f"\n[REBASELINE] winner on BALANCED acc = '{best_tag}'  CV={best_cv:.5f}  ({len(best_members)} members)")
print(f"[REBASELINE] members = {best_members}")

# write the corrected submission from the winner
_, full, _, _, X_test = blend(best_members, y)
make_submission(full, X_test, out_path=os.path.join(ROOT, "subs", "submission.csv"))
print(f"[REBASELINE] wrote subs/submission.csv from the balanced-acc winner (CV {best_cv:.5f})")

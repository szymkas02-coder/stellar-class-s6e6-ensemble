"""Final curated blend: greedy-select the best subset from ALL current OOFs, then confirm on full data.
Compares greedy pick vs the current manual best (17-strong + lgbm_rich = 0.96935)."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend, greedy_select, make_submission
from src.oof import list_oof_names
train, _ = load_raw(); y = get_y(train)
all_names = list_oof_names()
print(f"[pool] {len(all_names)} OOFs available", flush=True)

# 1) greedy forward selection over the WHOLE pool (ranks on a subsample, fast)
chosen, split_acc = greedy_select(all_names, y)
print(f"[greedy] chose {len(chosen)}: {chosen}", flush=True)

# 2) confirm the greedy pick on full-data honest nested-CV
cv_greedy, full_g, _, _, Xt_g = blend(chosen, y)
print(f"[confirm] greedy subset full-CV = {cv_greedy:.5f}", flush=True)

# 3) the current manual best for comparison
have = set(all_names)
base = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','mlp_s1','mlp_s42',
        'realmlp_s42','rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42']
manual = [m for m in base if m in have] + ['lgbm_rich_s42']
cv_manual, full_m, _, _, Xt_m = blend(manual, y)
print(f"[manual] 17+lgbm_rich full-CV = {cv_manual:.5f}", flush=True)

# 4) write whichever is better
if cv_greedy > cv_manual:
    make_submission(full_g, Xt_g, out_path=os.path.join(ROOT, "subs", "submission.csv"))
    print(f"[FINAL] greedy WINS {cv_greedy:.5f} > {cv_manual:.5f} -> wrote greedy submission", flush=True)
else:
    print(f"[FINAL] manual >= greedy ({cv_manual:.5f} >= {cv_greedy:.5f}) -> keep current submission", flush=True)
print(f"[SUMMARY] greedy={cv_greedy:.5f} manual={cv_manual:.5f}", flush=True)

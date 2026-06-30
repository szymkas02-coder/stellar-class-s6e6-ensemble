"""FAITHFUL reproduction of Deotte's gpu-logistic-regression-stacker (LB 0.97101).

We now have ALL 19 of his exact STACKING_FILES members locally (dt_xgb3 recovered after fixing
its G,S,Q->G,Q,S column order). This runs his EXACT recipe on his EXACT 19-member pool so we can
see how close we get to 0.97101 and isolate any residual gap:
  - LOGIT transform log(p/(1-p)) clipped +-30
  - 5-SEED BAG (seeds 42..46, each its own 5-fold StratifiedKFold, OOF+test averaged)
  - multinomial logreg, C=0.1, class_weight='balanced' per fold
  - STACK ALL 19, no selection

Also reports a few variants so we know what (if anything) we'd change to match him.
"""
import sys, os, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from src.data import load_raw, get_y
from src.oof import load_oof, list_oof_names
from src.deotte_stacker import stacker_cv, t_logit, t_logprob
from src.config import CLASSES, SAMPLE_SUB_CSV

# Deotte's exact 19 STACKING_FILES -> our local OOF names (dt_ = his own; fa_ = fachri's rebundle).
DEOTTE19 = {
    'xgb-0': 'dt_xgb0', 'xgb-1': 'dt_xgb1', 'xgb-3': 'dt_xgb3', 'xgb-5': 'fa_xgb5', 'xgb-6': 'dt_xgb6',
    'cat-0': 'dt_cat0', 'cat-3': 'dt_cat3', 'lgbm-3': 'fa_lgbm3', 'lgbm-5': 'dt_lgbm5',
    'realmlp-0': 'dt_realmlp0', 'realmlp-1': 'fa_realmlp1', 'realmlp-2': 'dt_realmlp2', 'realmlp-5': 'fa_realmlp5',
    'tabm-0': 'dt_tabm0', 'tabm-1': 'dt_tabm1', 'tabicl-2': 'fa_tabicl2',
    'logreg-1': 'fa_logreg1', 'nn-1': 'fa_nn1', 'nn-2': 'fa_nn2',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-sub", action="store_true")
    args = ap.parse_args()
    train, _ = load_raw(); y = get_y(train)
    have = set(list_oof_names())
    members = [v for v in DEOTTE19.values()]
    missing = [k for k, v in DEOTTE19.items() if v not in have]
    assert not missing, f"missing: {missing}"
    print(f"[repro] Deotte's exact {len(members)} members all present", flush=True)

    # His exact config = logit, C=0.1, 5-seed bag.
    print("\n=== Deotte's EXACT recipe on his EXACT 19 ===", flush=True)
    bacc_exact = stacker_cv(members, y, t_logit, C=0.1, n_seeds=5)
    print(f"  logit C=0.1 5seed (= HIS recipe)   BAC={bacc_exact:.5f}", flush=True)

    # Variants to understand the residual gap
    print("\n=== variants (same 19 members) ===", flush=True)
    for tag, tf, C, ns in [
        ("logit  C=0.1 1seed", t_logit, 0.1, 1),
        ("logit  C=0.3 5seed", t_logit, 0.3, 5),
        ("logit  C=1.0 5seed", t_logit, 1.0, 5),
        ("log(p) C=0.3 5seed", t_logprob, 0.3, 5),
        ("log(p) C=0.1 5seed", t_logprob, 0.1, 5),
    ]:
        print(f"  {tag:22s} BAC={stacker_cv(members, y, tf, C=C, n_seeds=ns):.5f}", flush=True)

    if args.write_sub:
        bacc, test_pred = stacker_cv(members, y, t_logit, C=0.1, n_seeds=5, return_test=True)
        sub = pd.read_csv(SAMPLE_SUB_CSV)
        sub["class"] = [CLASSES[i] for i in test_pred.argmax(1)]
        out = os.path.join(ROOT, "subs", "submission_deotte19.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sub.to_csv(out, index=False)
        print(f"\n[repro] wrote {out}  (his exact recipe, CV BAC={bacc:.5f})", flush=True)


if __name__ == "__main__":
    main()

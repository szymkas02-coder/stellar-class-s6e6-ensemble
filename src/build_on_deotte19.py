"""BUILD ON TOP of Deotte's exact 19 (the proven LB-best set, CV 0.97021 -> LB 0.97088).

Start from his 19 and ADD our decorrelated-and-strong own members one batch at a time, to see
if any lifts the honest CV above 0.97021. Members that lift go into the next ship candidate.
Uses the SAME stacker recipe as the reproduction (logit, C=0.1, 5-seed bag) so the comparison is
apples-to-apples, and writes the best submission.

Runs on Kaggle (heavy: many 5-seed-bag stacker fits).
"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.oof import list_oof_names
from src.deotte_stacker import stacker_cv, t_logit
from src.config import CLASSES, SAMPLE_SUB_CSV
import pandas as pd

OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.join(ROOT, "subs")

DEOTTE19 = ['dt_xgb0', 'dt_xgb1', 'dt_xgb3', 'fa_xgb5', 'dt_xgb6', 'dt_cat0', 'dt_cat3',
            'fa_lgbm3', 'dt_lgbm5', 'dt_realmlp0', 'fa_realmlp1', 'dt_realmlp2', 'fa_realmlp5',
            'dt_tabm0', 'dt_tabm1', 'fa_tabicl2', 'fa_logreg1', 'fa_nn1', 'fa_nn2']

# Our decorrelated-and-strong own members + the recovered/GPU ones not already in his 19.
OUR_ADDS = ['cat_rawsky2_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_rawsky3wG_s42',
            'histgb_s1', 'realmlp_s42', 'lgbm_rawsky_s42', 'lgbm_rawsky2finew_s42']


def score(members, y):
    return stacker_cv(members, y, t_logit, C=0.1, n_seeds=5)


def main():
    train, _ = load_raw(); y = get_y(train)
    have = set(list_oof_names())
    base = [m for m in DEOTTE19 if m in have]
    adds = [m for m in OUR_ADDS if m in have]
    print(f"[build] base(Deotte19)={len(base)}  candidate adds={adds}", flush=True)

    base_cv = score(base, y)
    print(f"\n[build] BASE Deotte19  CV={base_cv:.5f}", flush=True)

    # 1) greedy: try each add individually on top of the 19
    print("\n=== individual adds on top of Deotte19 ===", flush=True)
    solo = {}
    for m in adds:
        cv = score(base + [m], y)
        solo[m] = cv
        print(f"  +{m:24s} CV={cv:.5f}  ({cv-base_cv:+.5f})", flush=True)

    # 2) keep all adds that individually helped, test the union
    helpful = [m for m in adds if solo[m] > base_cv]
    best_members, best_cv, best_tag = base, base_cv, "Deotte19"
    if helpful:
        cv_all = score(base + helpful, y)
        print(f"\n[build] Deotte19 + ALL helpful {helpful}  CV={cv_all:.5f}", flush=True)
        if cv_all > best_cv:
            best_members, best_cv, best_tag = base + helpful, cv_all, f"Deotte19+{len(helpful)}helpful"
    # also consider single best add
    if solo:
        m_best = max(solo, key=solo.get)
        if solo[m_best] > best_cv:
            best_members, best_cv, best_tag = base + [m_best], solo[m_best], f"Deotte19+{m_best}"

    print(f"\n[build] BEST = {best_tag}  CV={best_cv:.5f}  ({len(best_members)} members)", flush=True)
    # write submission for the best (with test preds)
    bacc, test_pred = stacker_cv(best_members, y, t_logit, C=0.1, n_seeds=5, return_test=True)
    sub = pd.read_csv(SAMPLE_SUB_CSV)
    sub["class"] = [CLASSES[i] for i in test_pred.argmax(1)]
    os.makedirs(OUT_DIR, exist_ok=True)
    sub.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
    json.dump({"best_tag": best_tag, "cv_bacc": float(best_cv), "members": best_members,
               "base_cv": float(base_cv), "solo": {k: float(v) for k, v in solo.items()}},
              open(os.path.join(OUT_DIR, "build_result.json"), "w"), indent=2)
    print(f"[build] wrote submission.csv (tag={best_tag}, CV={bacc:.5f})", flush=True)


if __name__ == "__main__":
    main()

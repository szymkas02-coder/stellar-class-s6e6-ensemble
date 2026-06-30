"""Kaggle blend-test: do the 2 NEW members lift the shipped-22 blend?
  - dt_xgb3       (recovered Deotte member, col-order fixed, solo 0.9651)
  - xgb_rawsky3wG_s42 (our GPU XGBoost on rawsky3_wide, solo 0.96516)

Tries the 22-baseline and each addition (and both), reports full nested-CV balanced acc,
and writes submission.csv for the BEST set. Runs on Kaggle (heavy = many full-data blends).
"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend, make_submission
from src.oof import list_oof_names

OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.join(ROOT, "subs")

SHIP22 = ['dt_lgbm5', 'dt_tabm1', 'dt_xgb6', 'fa_lgbm5_v1', 'fa_local_cat202_ext020',
          'fa_local_realmlp208_fixedcats', 'fa_local_tabm217', 'fa_local_xgb242_drop20',
          'fa_omid_fttransformer', 'fa_realmlp5', 'fa_tabm1_v1', 'fa_xgb6_v1',
          'cat_rawsky2_s42', 'histgb_s1', 'realmlp_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_s42',
          'dt_xgb0', 'dt_xgb1', 'dt_cat0', 'dt_cat3']


def main():
    train, _ = load_raw(); y = get_y(train)
    have = set(list_oof_names())
    base = [m for m in SHIP22 if m in have]
    runs = {
        "ship22 (baseline)": base,
        "ship22 + dt_xgb3": base + (['dt_xgb3'] if 'dt_xgb3' in have else []),
        "ship22 + gpuxgb": base + (['xgb_rawsky3wG_s42'] if 'xgb_rawsky3wG_s42' in have else []),
        "ship22 + both": base + [m for m in ['dt_xgb3', 'xgb_rawsky3wG_s42'] if m in have],
    }
    results = {}
    for tag, members in runs.items():
        members = sorted(set(members))
        print(f"\n===== {tag}: {len(members)} members =====", flush=True)
        cv, full, _, _, X_test = blend(members, y)
        results[tag] = (cv, members, full, X_test)

    print("\n===== SUMMARY (full nested-CV balanced acc) =====", flush=True)
    for tag, (cv, m, *_ ) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        print(f"  {cv:.5f}  [{len(m):2d}]  {tag}", flush=True)

    best_tag = max(results, key=lambda k: results[k][0])
    cv, members, full, X_test = results[best_tag]
    print(f"\n[best] {best_tag}  CV={cv:.5f}", flush=True)
    make_submission(full, X_test, out_path=os.path.join(OUT_DIR, "submission.csv"))
    json.dump({"best_tag": best_tag, "cv_bacc": float(cv), "members": members,
               "all": {t: float(v[0]) for t, v in results.items()}},
              open(os.path.join(OUT_DIR, "newmembers_result.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

"""Deadline-push blend search over the WHOLE pool (ours + all externals + the new ravi20076 OOFs).

⏱️ HARD TIME BUDGET: it is the LAST competition day. Every job must finish in <~6h (the 12h Kaggle
wall is NOT a target). So: RANK candidate adds with the cheap n_seeds=1 stacker (~4 min each), and
spend the expensive 5-seed bag (~20 min each) ONLY on the final winning set. No open-ended greedy
over the full ~133-member pool (that is hours of evals) — candidates are bounded shortlists.

Three modes, one per Kaggle kernel (distinct slugs, run concurrently):

  --mode deotte19_plus   start from the proven LB-champion Deotte-19 (his recipe: logit/C=0.1).
                         RANK each candidate add (3 ravi + our 8 decorrelated own) with 1-seed on
                         top of the 19; keep the ones that help; 5-seed-bag the kept union + the
                         base for the submission. Safest ship candidate (built on the LB champ).

  --mode curated_plus    take a strong CURATED externals shortlist (the lean-22-ish set) and test
                         adding the ravi members; 1-seed rank, 5-seed finalize. A second opinion
                         from a different (broader) base than the strict Deotte-19.

  --mode stackall_ravi   Deotte's exact recipe (logit/C=0.1/5-seed) on his-19 + the 3 ravi members
                         as a single "stack all strong, no pruning" set, + the base-19 for ref.

All modes write submission.csv + search_result.json to /kaggle/working.
Run on Kaggle:  python -m src.search_blend --mode <mode>
"""
from __future__ import annotations
import sys, os, json, argparse, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from src.data import load_raw, get_y
from src.oof import list_oof_names
from src.deotte_stacker import stacker_cv, t_logit
from src.config import CLASSES, SAMPLE_SUB_CSV

OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else os.path.join(ROOT, "subs")
T0 = time.time()
def el():  # elapsed seconds, for the time-budget logs
    return time.time() - T0

DEOTTE19 = ['dt_xgb0', 'dt_xgb1', 'dt_xgb3', 'fa_xgb5', 'dt_xgb6', 'dt_cat0', 'dt_cat3',
            'fa_lgbm3', 'dt_lgbm5', 'dt_realmlp0', 'fa_realmlp1', 'dt_realmlp2', 'fa_realmlp5',
            'dt_tabm0', 'dt_tabm1', 'fa_tabicl2', 'fa_logreg1', 'fa_nn1', 'fa_nn2']

# The new ravi20076 members (rv_gnn is the most decorrelated thing in the whole pool ~0.94 vs 0.99).
RAVI = ['rv_gnn', 'rv_ml', 'rv_realmlp']

# Our own decorrelated-and-strong members worth trying on top of his 19.
OUR_ADDS = ['cat_rawsky2_s42', 'tabm_rawsky2w_s42', 'xgb_raw_s42', 'xgb_rawsky3wG_s42',
            'histgb_s1', 'realmlp_s42', 'lgbm_rawsky_s42', 'lgbm_rawsky2finew_s42']

# A broader curated shortlist of strong DECORRELATED externals (different pipelines), for curated_plus.
CURATED_EXTRA = ['fa_realmlp5', 'fa_xgb3', 'fa_yekenot_realmlp', 'fa_local_realmlp214_richfe',
                 'fa_omid_flaml', 'fa_local_cat202_ext020', 'fa_local_tabm217',
                 'fa_omid_fttransformer', 'lz_lgb_midnight']


def score(members, y, n_seeds=5):
    return stacker_cv(members, y, t_logit, C=0.1, n_seeds=n_seeds)


def write_sub(members, y, tag, extra):
    bacc, test_pred = stacker_cv(members, y, t_logit, C=0.1, n_seeds=5, return_test=True)
    sub = pd.read_csv(SAMPLE_SUB_CSV)
    sub["class"] = [CLASSES[i] for i in test_pred.argmax(1)]
    os.makedirs(OUT_DIR, exist_ok=True)
    sub.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
    info = {"mode_tag": tag, "cv_bacc": float(bacc), "n_members": len(members), "members": members}
    info.update(extra)
    json.dump(info, open(os.path.join(OUT_DIR, "search_result.json"), "w"), indent=2)
    print(f"\n[search] wrote submission.csv  tag={tag}  CV(5seed)={bacc:.5f}  "
          f"({len(members)} members)  elapsed={el()/60:.1f}min", flush=True)


def rank_and_keep(base, candidates, y):
    """1-seed RANK each candidate on top of base; keep those that help by >1e-5. Cheap (~4min each)."""
    base_cv1 = score(base, y, n_seeds=1)
    print(f"[rank] base 1-seed CV={base_cv1:.5f}  candidates={candidates}", flush=True)
    solo = {}
    for m in candidates:
        cv = score(base + [m], y, n_seeds=1)
        solo[m] = cv
        print(f"  +{m:24s} 1seed CV={cv:.5f}  ({cv-base_cv1:+.5f})  [t={el()/60:.0f}min]", flush=True)
    keep = [m for m in candidates if solo[m] > base_cv1 + 1e-5]
    return base_cv1, solo, keep


def mode_deotte19_plus(y, have):
    base = [m for m in DEOTTE19 if m in have]
    cands = [m for m in (RAVI + OUR_ADDS) if m in have]
    base_cv1, solo, keep = rank_and_keep(base, cands, y)
    print(f"\n[deotte19_plus] kept (helped @1seed): {keep}", flush=True)

    # 5-seed the honest base and the kept-union; ship whichever is higher (>= base by a real margin).
    base_cv5 = score(base, y, n_seeds=5)
    cand_set = base + keep
    cand_cv5 = score(cand_set, y, n_seeds=5) if keep else base_cv5
    print(f"[deotte19_plus] base 5seed={base_cv5:.5f}  base+kept 5seed={cand_cv5:.5f}", flush=True)
    if keep and cand_cv5 > base_cv5 + 1e-5:
        final, tag = cand_set, f"deotte19+{len(keep)}adds"
    else:
        final, tag = base, "deotte19_base"
    write_sub(final, y, tag,
              {"base_cv5": float(base_cv5), "cand_cv5": float(cand_cv5),
               "kept": keep, "solo_on_base_1seed": {k: float(v) for k, v in solo.items()}})


def mode_curated_plus(y, have):
    base = [m for m in (DEOTTE19 + CURATED_EXTRA) if m in have]
    base = list(dict.fromkeys(base))  # dedup, keep order
    cands = [m for m in (RAVI + ['xgb_rawsky3wG_s42', 'cat_rawsky2_s42']) if m in have]
    base_cv1, solo, keep = rank_and_keep(base, cands, y)
    print(f"\n[curated_plus] base size={len(base)}  kept: {keep}", flush=True)
    base_cv5 = score(base, y, n_seeds=5)
    cand_set = list(dict.fromkeys(base + keep))
    cand_cv5 = score(cand_set, y, n_seeds=5) if keep else base_cv5
    print(f"[curated_plus] base 5seed={base_cv5:.5f}  base+kept 5seed={cand_cv5:.5f}", flush=True)
    final = cand_set if (keep and cand_cv5 > base_cv5 + 1e-5) else base
    tag = f"curated_plus({len(final)})"
    write_sub(final, y, tag,
              {"base_cv5": float(base_cv5), "cand_cv5": float(cand_cv5), "kept": keep,
               "solo_on_base_1seed": {k: float(v) for k, v in solo.items()}})


def mode_stackall_ravi(y, have):
    base = [m for m in DEOTTE19 if m in have]
    members = list(dict.fromkeys([m for m in (DEOTTE19 + RAVI) if m in have]))
    base_cv = score(base, y, n_seeds=5)
    cv = score(members, y, n_seeds=5)
    print(f"[stackall_ravi] base19 5seed={base_cv:.5f}  +ravi(all3) 5seed={cv:.5f}  "
          f"(delta {cv-base_cv:+.5f})", flush=True)
    # also gnn-only (the decorrelated one) as a variant
    m_gnn = list(dict.fromkeys(base + (['rv_gnn'] if 'rv_gnn' in have else [])))
    cv_gnn = score(m_gnn, y, n_seeds=5)
    print(f"[stackall_ravi] base19 + rv_gnn only 5seed={cv_gnn:.5f}  (delta {cv_gnn-base_cv:+.5f})", flush=True)
    # ship the best of the three
    options = {"base19": (base, base_cv), "base19+ravi3": (members, cv), "base19+gnn": (m_gnn, cv_gnn)}
    best = max(options, key=lambda k: options[k][1])
    final, final_cv = options[best]
    print(f"[stackall_ravi] BEST = {best}  CV={final_cv:.5f}", flush=True)
    write_sub(final, y, f"stackall_ravi:{best}",
              {"base_cv": float(base_cv), "cv_ravi3": float(cv), "cv_gnn": float(cv_gnn)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["deotte19_plus", "curated_plus", "stackall_ravi"])
    args = ap.parse_args()
    train, _ = load_raw(); y = get_y(train)
    have = set(list_oof_names())
    for n in RAVI:
        if n not in have:
            print(f"  !! WARNING: {n} not in pool (OOF dataset not re-versioned?)", flush=True)
    {"deotte19_plus": mode_deotte19_plus,
     "curated_plus": mode_curated_plus,
     "stackall_ravi": mode_stackall_ravi}[args.mode](y, have)
    print(f"\n[search] DONE mode={args.mode}  total elapsed={el()/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()

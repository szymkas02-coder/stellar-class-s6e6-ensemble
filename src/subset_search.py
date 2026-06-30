"""Subset search over ALL OOFs to find a blend member set that beats the shipped 0.96873.

The blend is ~saturated (logreg L2 already soft-selects), so the realistic upside is a LEANER
set at ~equal CV, occasionally +0.0001-0.0003 by pruning correlated-noise members the L2 can't
fully neutralize. This CANNOT beat the ~0.9687 linear-combination ceiling of the available OOFs.

Strategy (all on the FAST single-split subsample scorer `_fast_score`, ~ms each):
  1. greedy FORWARD  (start best single, add best)
  2. greedy BACKWARD (start ALL, drop worst until no gain)
  3. random-restart HILL-CLIMB (N restarts, toggle membership)
Then the top-K DISTINCT candidates are confirmed on the honest full-data nested-CV blend().

Hard wall-clock cap (default 25 min for the search) so we leave time to validate; abort cleanly.

Run: python kaggle_run/subset_search.py            (default 25-min search budget)
     python kaggle_run/subset_search.py --budget 1500 --restarts 40
"""
from __future__ import annotations
import sys, os, time, argparse, json, warnings
# the fast single-split scorer intentionally caps lbfgs at max_iter (ranking only), which
# spams ConvergenceWarning and buries the real progress log — silence it for this script.
warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_raw, get_y
from src.blend import blend, make_submission, _fast_score, stack_log, _stack
from src.oof import list_oof_names
from src.config import CV_SEED, N_CLASSES
from src.cv import get_folds

# On Kaggle write results to /kaggle/working; locally to the repo.
OUT_DIR = "/kaggle/working" if os.path.exists("/kaggle/working") else ROOT

# lbfgs iteration cap for the SELECTION scorer (ranking only — see score()/_fast_score docstrings).
SEL_MAX_ITER = 150


def search(budget_s=1500, restarts=30, sel_rows=60000, C=1.0, n_validate=6, write_sub=False):
    train, _ = load_raw(); y = get_y(train)
    names = sorted(list_oof_names())
    n = len(names)
    print(f"[search] {n} OOFs; budget {budget_s}s; sel_rows {sel_rows}", flush=True)

    X_oof = stack_log(_stack(names, "oof"))
    tr_full, va_full = get_folds(y)[0]
    rng = np.random.default_rng(CV_SEED)
    tr = rng.choice(tr_full, size=min(sel_rows, len(tr_full)), replace=False)
    va = rng.choice(va_full, size=min(sel_rows, len(va_full)), replace=False)

    t0 = time.time()
    last_tick = [t0]
    def score(idx):
        # SEL_MAX_ITER kept low: selection only needs the RANKING, and capping lbfgs is ~5-7x faster
        # (the full pool's 390-feature balanced logreg otherwise hits 1000 iters ≈ 140s/fit → search
        # never finishes). The honest nested-CV validation at the end uses blend()'s full max_iter.
        return _fast_score(X_oof, y, sorted(idx), tr, va, C, max_iter=SEL_MAX_ITER)
    evals = [0]
    def sc(idx):
        evals[0] += 1
        # heartbeat at least every ~30s so progress is visible on long phases
        now = time.time()
        if now - last_tick[0] >= 30:
            print(f"[search][tick] phase running... {evals[0]} evals, {now - t0:.0f}s elapsed",
                  flush=True)
            last_tick[0] = now
        return score(idx)

    candidates = {}   # frozenset(idx) -> split-score

    # ---- baseline: the currently-shipped 30 (blend C) ----
    base30 = ['cat_s42','ftt_s42','histgb_s1','histgb_s42','lgbm_s1','lgbm_s42','realmlp_s42',
              'rf_s1','rf_s42','tabm_s1','tabm_s42','tabm_s7','tabnet_s42','xgb_s1','xgb_s42',
              'lgbm_rich_s42','lgbm_raw_s42','xgb_raw_s42','lgbm_rawskyfine_s42',
              'lgbm_rawskycoarse_s42','cat_rawsky_s42','xgb_rawskyfine_s42','xgb_rawskycoarse_s42',
              'cat_rawsky2_s42','lgbm_rawsky2w_s42','lgbm_rawskyw_s42','xgb_rawskyw_s42',
              'xgb_rawsky2coarsew_s42','mlp_rawsky2w_s42','mlp_rawskyw_s42']
    name2i = {nm: i for i, nm in enumerate(names)}
    base_idx = [name2i[b] for b in base30 if b in name2i]
    base_split = sc(base_idx)
    print(f"[search] shipped-30 split-acc baseline = {base_split:.5f}", flush=True)
    candidates[frozenset(base_idx)] = base_split

    # ---- solo ranking (reused by forward + climb seeding) ----
    solo = sorted(((sc([i]), i) for i in range(n)), reverse=True)
    solo_order = [i for _, i in solo]

    print(f"[search] solo ranking done; top-5 singles: "
          f"{[(round(s,5), names[i]) for s,i in solo[:5]]}", flush=True)

    # ---- 1) greedy FORWARD ----
    print("[search] phase 1/3: greedy FORWARD ...", flush=True)
    chosen = [solo_order[0]]; best = solo[0][0]
    remaining = set(range(n)) - set(chosen)
    while remaining and time.time() - t0 < budget_s * 0.4:
        cand_scores = sorted(((sc(chosen + [i]), i) for i in remaining), reverse=True)
        cs, ci = cand_scores[0]
        if cs > best + 1e-5:
            chosen.append(ci); remaining.discard(ci); best = cs
            print(f"[search]   forward +{names[ci]:30s} -> {best:.5f} ({len(chosen)} members)",
                  flush=True)
        else:
            break
    candidates[frozenset(chosen)] = best
    print(f"[search] forward: {len(chosen)} members, split-acc={best:.5f}", flush=True)

    # ---- 2) greedy BACKWARD ----
    # IMPORTANT: scoring a subset costs O(n_members) per logreg fit, so backward-FROM-ALL on a big
    # pool is pathologically slow (one full sweep of N drop-tests can exceed the whole budget, and the
    # time-gate only fires between sweeps). Two fixes: (a) seed backward from a BOUNDED set (top-K solo
    # ∪ forward pick), not all N; (b) check the deadline INSIDE the sweep and break, so it can never
    # overrun. This keeps backward useful (prune the curated set) without the 5-hour-sweep trap.
    bw_deadline = t0 + budget_s * 0.6
    K_back = min(45, n)                       # cap the backward start size
    seed_back = set(solo_order[:K_back]) | set(chosen)
    print(f"[search] phase 2/3: greedy BACKWARD (from {len(seed_back)} = top-{K_back}∪forward) ...",
          flush=True)
    cur = set(seed_back); best_b = sc(list(cur))
    improved = True
    while improved and len(cur) > 5 and time.time() < bw_deadline:
        improved = False
        best_drop = (best_b, None)
        for i in list(cur):
            if time.time() >= bw_deadline:    # inner deadline check — never overrun a sweep
                print("[search]   backward: hit time budget mid-sweep, stopping", flush=True)
                break
            s = sc(list(cur - {i}))
            if s > best_drop[0]:
                best_drop = (s, i)
        ds, di = best_drop
        if di is not None and ds > best_b + 1e-5:
            cur.discard(di); best_b = ds; improved = True
            print(f"[search]   backward -{names[di]:30s} -> {best_b:.5f} ({len(cur)} members)",
                  flush=True)
    candidates[frozenset(cur)] = best_b
    print(f"[search] backward: {len(cur)} members, split-acc={best_b:.5f}", flush=True)
    print("[search] phase 3/3: random-restart HILL-CLIMB ...", flush=True)

    # ---- 3) random-restart HILL-CLIMB ----
    rng2 = np.random.default_rng(123)
    best_climb_idx, best_climb = None, -1
    r = 0
    while time.time() - t0 < budget_s and r < restarts:
        r += 1
        # seed from a random subset of the top-25 solo models (size 10-22)
        top = solo_order[:25]
        k = rng2.integers(10, min(23, len(top)))
        cur = set(rng2.choice(top, size=k, replace=False).tolist())
        cbest = sc(list(cur))
        moved = True
        while moved and time.time() - t0 < budget_s:
            moved = False
            order = list(range(n)); rng2.shuffle(order)
            for i in order:
                trial = cur - {i} if i in cur else cur | {i}
                if len(trial) < 5:
                    continue
                s = sc(list(trial))
                if s > cbest + 1e-5:
                    cur = trial; cbest = s; moved = True
                    break
        candidates[frozenset(cur)] = cbest
        if cbest > best_climb:
            best_climb, best_climb_idx = cbest, set(cur)
        print(f"[search] climb r{r}: {len(cur)} members split-acc={cbest:.5f} "
              f"(best {best_climb:.5f}) [{evals[0]} evals, {time.time()-t0:.0f}s]", flush=True)

    print(f"\n[search] DONE search: {evals[0]} evals in {time.time()-t0:.0f}s; "
          f"{len(candidates)} distinct candidate sets", flush=True)

    # ---- pick top distinct candidates by split-acc, validate on full nested-CV ----
    ranked = sorted(candidates.items(), key=lambda kv: -kv[1])
    seen = set(); to_validate = []
    for fs, sa in ranked:
        if fs in seen:
            continue
        seen.add(fs)
        to_validate.append((fs, sa))
        if len(to_validate) >= n_validate:
            break

    print(f"\n===== VALIDATING top {len(to_validate)} candidates on FULL nested-CV =====", flush=True)
    results = []
    # always include shipped-30 as the reference, validated FIRST so we have a baseline even if
    # the kernel times out mid-validation.
    base_fs = frozenset(base_idx)
    val_sets = [("shipped-30", base_fs)] + [
        (f"cand{j} (split={sa:.5f})", fs) for j, (fs, sa) in enumerate(to_validate) if fs != base_fs]
    for tag, fs in val_sets:
        members = sorted(names[i] for i in fs)
        cv, full, _, _, X_test = blend(members, y)
        results.append((cv, len(members), tag, members, full, X_test))
        print(f"  -> {tag}: {len(members)} members, FULL BAL-CV={cv:.5f}", flush=True)
        # checkpoint after every validation so an overnight timeout still leaves the best-so-far
        _dump_results(results)

    print("\n===== SUMMARY (full nested-CV balanced acc) =====", flush=True)
    for cv, k, tag, *_ in sorted(results, key=lambda r: -r[0]):
        print(f"  {cv:.5f}  [{k:2d}]  {tag}", flush=True)
    best = max(results, key=lambda r: r[0])
    cv, k, tag, members, full, X_test = best
    print(f"\n[search] BEST: {cv:.5f} ({k} members) — {tag}", flush=True)
    print(f"[search] members: {members}", flush=True)
    if write_sub:
        make_submission(full, X_test, out_path=os.path.join(OUT_DIR, "submission.csv"))
    return best


def _dump_results(results):
    """Write the current ranking + the best member list to OUT_DIR (checkpoint)."""
    rows = sorted(([cv, k, tag, members] for cv, k, tag, members, *_ in results), key=lambda r: -r[0])
    out = {"ranking": [{"bal_cv": cv, "n": k, "tag": tag, "members": m} for cv, k, tag, m in rows],
           "best": rows[0] if rows else None}
    with open(os.path.join(OUT_DIR, "subset_search_result.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1500, help="search wall-clock budget (s)")
    ap.add_argument("--restarts", type=int, default=30)
    ap.add_argument("--sel-rows", type=int, default=60000)
    ap.add_argument("--n-validate", type=int, default=6, help="top-K candidates to confirm on full CV")
    ap.add_argument("--write-sub", action="store_true", help="write submission.csv for the best set")
    args = ap.parse_args()
    search(args.budget, args.restarts, args.sel_rows, n_validate=args.n_validate,
           write_sub=args.write_sub)

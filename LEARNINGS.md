# LEARNINGS.md

A running log of every experiment, its CV score, and what it taught me. This file *is* the
deliverable for a learning playground — append to it, never rewrite history.

Methodology + rules live in [CLAUDE.md](CLAUDE.md). TL;DR: many diverse single models, each with
5-fold OOF (seed 42, frozen), blended by **multinomial logistic regression** on stacked OOF probs.
Metric = **BALANCED accuracy** (mean per-class recall, 3-class GALAXY/QSO/STAR) — 🛑 CORRECTED
2026-06-25; we optimised PLAIN accuracy for most of the project, see the metric-correction entry in
the log. Borrowed from Chris Deotte's writeup (his comp was a *different*, binary-AUC competition —
we took the method, not the metric).

---

## ⭐⭐ HEADLINE PRINCIPLE (2026-06-22) — what actually pushes the blend score

We push the score with **BOTH levers: DECORRELATION *and* HEAVY TUNING.** A model earns a place in the
blend if it is EITHER:
  - **(a) strong AND decorrelated** — different *in kind* (different feature basis / different model family
    that makes different errors) and still reasonably accurate; OR
  - **(b) VERY strong, even if highly correlated** — a better anchor lifts a logreg blend even at ~0.997
    corr, because the meta-model just reweights onto it.

What does NOT help: weak-AND-correlated (redundant noise), and — the subtle one — a model that is strong
but only *ties* the current best anchor without beating it (correlated + not-stronger ⇒ flat). So the
operational test for any new model is: **"Is it decorrelated-and-decent, OR strictly stronger than the
best model already in the blend?"** If neither, it won't move the needle.

This is the single frame that reconciles every 2026-06-22 result below: rich features (heavy tuning →
stronger anchor) broke the 0.96887 "ceiling" → **0.96935**; subset/generative models (decorrelated but
weak) stayed flat; xgb_heavy/xgb_richheavy (strong but only TIED the anchor, ~0.997 corr) stayed flat;
raw-features (strong 0.96745 but ~0.995 corr ⇒ redundant) stayed flat. Both levers, judged per the test
above. (Detailed entries below.)

---

## 🏁 2026-06-30 (LAST DAY) — imported ravi20076 OOFs (incl. a GNN); pushed 3 bounded blend-search jobs

**Context:** competition deadline is the last day; user wants the best blend out of what we have, with
jobs finishing in <~8h. Champion remains **LB 0.97088** (Deotte-19 reproduction, `deotte-repro19`).

**`build-on-deotte19` (collected):** adding our own members on top of his 19 → best CV **0.97023**
(`+xgb_rawsky3wG_s42`, +0.00002). Below the ship threshold (no real margin over the 0.97021 base) →
**our own members are exhausted as a lever** (consistent with the saturated-pool finding). NOT shipped.

**NEW OOFs imported — `ravi20076/playgrounds6e6publicmodelsv1`** (prefix `rv_`, via `import_npy_oof.py`
after staging parquet→npy). 3 members, all passed the ≥0.90 alignment gate:
| member | bal-acc | corr to Deotte-19 mean-OOF |
|---|---|---|
| rv_ml | 0.96655 | 0.9938 |
| rv_realmlp | 0.96533 | 0.9954 |
| **rv_gnn** | 0.93448 | **0.9414** ← by far the most DECORRELATED member in the whole pool (a GNN family we had zero of) |
`rv_gnn` is weak solo but is the genuinely-new decorrelated family the saturated blend has been missing —
exactly the profile that lifts a level-1 blend even at low solo CV. (The other public datasets surfaced —
`raunakdey07`, `fachri00/s6e6-submission`, `safar1`, `mehrankazeminia` — are TEST-submission CSVs named by
LB score, NOT OOF → can't stack. Skipped per the catalog rule. `ravi20076` was the only one with real OOF.)

**3 Kaggle jobs (all COMPLETE, CPU, <~2h each — 1-seed RANK + 5-seed only on finalists; `src/search_blend.py`):**
| slug | best 5-seed CV | verdict |
|---|---|---|
| `search-deotte19-plus` | base19 **0.97021** | adds all HURT/flat: greedy "kept" {xgb_rawsky3wG,histgb} → 0.97014 (worse); rv_* all below base @1seed |
| `search-curated-plus`  | base27 0.97019 | nothing kept; all rv_* + own adds hurt the 27-member curated base |
| `search-stackall-ravi` | base19 0.97021 | base19 > base19+gnn 0.97018 > base19+ravi3 0.97009 — ravi members strictly HURT |

**❌ RESULT — the ravi OOFs (incl. the decorrelated GNN) do NOT lift the blend.** rv_gnn was the wildcard
(corr 0.9414, most decorrelated in pool) but it's too WEAK solo (0.93448) to add independent signal on top
of an already-strong 19-member blend — the classic "decorrelated-but-not-strong-enough" failure (see the
HEADLINE PRINCIPLE: a member must be decorrelated-AND-decent OR strictly stronger; rv_gnn is neither). Per
the ship rule (≥~+0.0002 over 0.97021) **nothing cleared the margin → did NOT ship.**

**🏁 FINAL SUBMISSION = the champion LB 0.97088** (Deotte-19 reproduction, already submitted 2026-06-28,
Kaggle sub 54139506 — confirmed our best public LB). `subs/submission.csv` set to that file (+ a named copy
`subs/submission_FINAL_deotte19_lb0.97088.csv`). No re-submit needed (today's search found nothing better;
re-submitting a worse/equal file would only waste a slot). **Project's honest final standing: LB 0.97088,
balanced-CV 0.97021.** The level-1 blend is genuinely saturated; the realistic public ceiling (~0.9709–0.9710)
is public-slice-bound. Our own members AND the available decorrelated public OOFs are both exhausted as levers.

---

## ❌ NULL RESULT (2026-06-28) — the Deotte STACKER-RECIPE hypothesis is FALSIFIED; logit does NOT help

Fetched the 5 in-flight jobs from 2026-06-27. The 2-axis stacker sweep (transform/config × member-pool,
all running `src/deotte_stacker.py`) finished. **The central hypothesis of the whole last push — that the
LOGIT transform `log(p/(1-p))` is Deotte's +0.0009 lever — is WRONG.** In every pool, our `log(p)` (config
`A_ours`) ties or beats every logit variant:

| pool | A_ours log(p) C=0.3 | B_logit C=0.3 | C_logit C=0.1 | D_logit C=0.1 5seed |
|---|---|---|---|---|
| ship18 (18) | **0.97014** | 0.97007 | 0.97005 | 0.97014 |
| strong (85) | **0.97015** | 0.96999 | 0.97004 | 0.97008 |
| all (126)   | 0.97000 | 0.96990 | 0.96993 | **0.97012** |

csweep (strong pool, logit locked): best C=0.02 → BAC 0.97011; C is flat across 0.02–3.0 (all 0.9700±0.0001).

**Conclusions:**
1. **Logit transform: no help** (consistently −0.0001 to −0.0002 vs log(p)). Do NOT swap `blend.py:stack_log`.
2. **5-seed-bag: noise** (D ties A on ship18, helps a hair only on the noisy all-pool). Not worth the cost.
3. **C and pool size: noise.** Everything lands at 0.9701 ± 0.0002. Best single cell = strong-A 0.97015, a
   +0.00004 "gain" over shipped 0.97011 = pure noise. The shipped lean-18 set remains as good as anything.
4. **DID NOT SHIP.** All 4 candidate submission.csvs agree 99.5–99.9% with the shipped one (ab: 311 diff
   rows; strong/all/csweep: ~1000–1170 diff rows) — flipping ~1000 rows for a 0.00004 CV delta is an
   overfit risk, not an improvement. Spending an LB submission on noise is a bad trade. **Kept 0.97021.**
5. **The +0.0009 gap to Deotte's 0.97101 is NOT in these stacker knobs.** Whatever explains it is elsewhere
   — most likely OOF members we don't import, or his exact pool composition — not transform/C/seed-bag/pool.
6. b3-cat-rawsky3w-lean hit the **12h wall again → CANCELLED**. Deep-cat feature push is fully exhausted;
   stop retrying it.

**Bottom line: the stacker recipe is a dead end on our pool. The blend is genuinely saturated at 0.97021.**
Next real lever (if any) = NEW decorrelated OOF members we don't yet have (RealMLP family, or more public
OOFs), not stacker tuning.

### ✅ WHY Deotte hits 0.97101 and we don't — it IS the POOL, specifically 5 missing members
Re-read his `gpu-logistic-regression-stacker.ipynb` `STACKING_FILES`. He stacks exactly **20** members.
Cross-referenced against our 52 imported externals (dt_/fa_/lz_): **we are MISSING 5 of his 20**:
- `xgb-0` (`cdeotte/xgb-v0-for-s6e6`)
- `xgb-1` (`cdeotte/xgb-v1-for-s6e6`)
- `xgb-3` (`cdeotte/xgb-v3-for-s6e6`) — note `fa_xgb3` is FACHRI's xgb3, a DIFFERENT pipeline, not this one
- `cat-0` (`cdeotte/cat-v0-for-s6e6`)
- `cat-3` (`cdeotte/cat-v3-for-s6e6`)
The 15 we DO have (realmlp-0/1/2/5, tabm-0/1, tabicl-2, lgbm-3/5, logreg-1, nn-1/2, xgb-5/6) come via dt_
(his consolidated dataset) and fa_ (fachri re-bundled 5 of his). His **whole stacker is just our exact
method (multinomial LR on stacked OOF, balanced weights, argmax) on a slightly DIFFERENT 20-member pool.**
His recipe knobs (logit/C/5-seed) are cosmetic — confirmed by our ablation. The 0.0009 is **pool composition**:
those 5 missing GBDT members carry a small independent component our pool lacks. **Action to close it:**
import the 5 from their source notebooks (they live as notebook OUTPUTS `cdeotte/{xgb-v0,xgb-v1,xgb-v3,
cat-v0,cat-v3}-for-s6e6`, layouts: csv id-col or .npy — `import_deotte_oof.py`/`import_npy_oof.py` handle
both), add to the pool, re-blend. NOTE his BOOST=1.0 (no STAR up-weight) and C=0.1 — but those are noise here.

### 🏆 SHIPPED + LB-CONFIRMED (2026-06-28) — NEW PROJECT BEST 0.97057, the pool-gap diagnosis is PROVEN
Imported the 5 missing members (`kaggle_run/import_deotte5.py` from `kaggle kernels output cdeotte/<nb>`).
**4 of 5 passed the alignment gate; `dt_xgb3` REJECTED** (bal-acc 0.327 = chance — its OOF rows are saved
in a different order than ours and it has no id col to realign, so unrecoverable; `fa_xgb3` is fachri's
different pipeline, not a substitute). Imported with `dt_` prefix:
| new member | solo bal-acc |
|---|---|
| dt_cat3 | **0.96892** (ties our strongest external) |
| dt_xgb1 | 0.96694 |
| dt_xgb0 | 0.96420 |
| dt_cat0 | 0.96321 |

**Adding all 4 to the shipped lean-18 → 22-member blend, balanced-CV 0.97011 → 0.97031 (+0.00020).** Clean
structured gain (NOT noise like the stacker knobs): the confusion matrix improved on ALL THREE classes.
**Submitted → public LB 0.97057** (was 0.97021; **+0.00036**). CV 0.97031 ↔ LB 0.97057, gap still ~0
(LB even a hair higher). **This is now within +0.0004 of Deotte's 0.97101 — and we got there purely by
fixing POOL COMPOSITION, exactly as the 2026-06-28 cross-ref predicted.** The new sub = `subs/submission.csv`
+ `write_best_sub.py` (22-member list). Confirms once more: for a saturated level-1 blend the live lever is
NEW decorrelated-and-strong MEMBERS, never the stacker recipe.
- Infra: quarantined a 0-byte truncated `test_deep_et_rawsky3w_s42.npy` (bad earlier download) to `oof/_quarantine/`.
- The new4 OOFs pushed to the `stellar-s6e6-oof` Kaggle dataset (new version) so Kaggle blend/search kernels see them.

### ⏳ IN-FLIGHT (2026-06-28) — Goal 2 (beat the blend) + Goal 3 (one strong own GPU model)
Two Kaggle jobs launched after the 0.97057 ship:
- **`oof-search-v2`** (CPU) — `src.subset_search --budget 2400 --restarts 30 --n-validate 8 --write-sub`
  over the full 134-OOF pool (now incl. new4). Baseline updated to the shipped-22 (0.97031 CV).
  Goal: a leaner/stronger member set that beats 0.97031. Writes submission.csv + subset_search_result.json.
- **`g3-xgb-rawsky3w-gpu`** (GPU T4) — `models.train_xgb --gpu --trials 60 --tune-sample 80000
  --features rawsky3_wide --topk 3 --te-max-card 2000 --suffix rawsky3wG`. The user's Goal 3: ONE strong
  own model + full feature set, pushed hard. **GPU enabled XGBoost** (`device='cuda'`) so a 60-trial Optuna
  search over the wide ~150+col rawsky3_wide bank is tractable (the user's exact point — perfect HP search
  on a big feature set needs GPU). Wired `--gpu` + `--te-max-card` into train_xgb + threaded te_max_card
  through tune/select_topk (NEW infra). Card-cap drops the 18 ultra-high-card (>2000) sky/colcol cat banks.
  ⚠️ Local XGBoost isn't CUDA-compiled (falls back to CPU w/ warning) — but Kaggle's GPU image IS, and the
  --gpu code path is validated locally (smoke). NOTE: rawsky3 deep-cat PLATEAUED before (b3 flat in blend);
  this is the XGBoost-on-GPU retry with a much wider+deeper tune space (depth≤13, n_est≤1200, wider reg).
  If its OOF is decorrelated-and-strong it earns a blend slot; if flat, it confirms rawsky3 is exhausted for
  GBDTs too (then the lever is RealMLP / more public OOFs).

### 🔬 WHY NOT EXACTLY 0.97101 — reproduced his exact setup; it's CV↔LB slice noise, not method (2026-06-28)
User asked: if we have his pool+method, why 0.97057 not his 0.97101? Investigated properly:
- **Recovered the last missing member `dt_xgb3`** — it was NOT row-misaligned; its 3 prob columns are in
  **GALAXY,STAR,QSO order, not GALAXY,QSO,STAR** (swapping cols 1↔2 → bacc 0.9651). Re-imported with the
  reorder. So we now have **ALL 19 of his exact STACKING_FILES members** locally (mapping in
  `src/reproduce_deotte.py:DEOTTE19`; dt_ = his own, fa_ = fachri's rebundle).
- **Ran his EXACT recipe on his EXACT 19** (logit log(p/(1-p))±30, C=0.1, 5-seed bag, per-fold balanced wt):
  **CV BAC = 0.97021.** Variants (logit C=0.3 5seed = 0.97018; etc.) all cluster at 0.9702.
- **The verdict:** his exact pool+recipe, reproduced in our hands, scores CV **0.97021 — LOWER than our own
  22-member blend (CV 0.97031, LB 0.97057)**. So 0.97101 is NOT reproducible from members+recipe (we have
  both exactly). The 0.97021→0.97101 gap (~0.0008) is **public-LB-slice variance** (the LB scores ~30% of
  test; his sub caught a favorable slice — our own CV→LB went +0.0003 the OTHER way, same noise). CLAUDE.md
  rule "trust CV over public LB" applies: chasing 0.97101 exactly = chasing leaderboard noise.
- ⚠️ The local 5-seed-bag run was too heavy for the laptop (dozens of full-577k fits) — user stopped it;
  NEW HARD RULE [[no-heavy-local-runs]]: seed-bags/sweeps go to Kaggle. Re-running the repro as Kaggle kernel
  `deotte-repro19` to get a submittable file + confirm the ~0.97021 LB.
- One real keeper: `dt_xgb3` (0.9651) is a recovered strong member now in the pool — may lift the blend.

### 🏆🏆 DEOTTE EXACT REPRODUCTION SUCCEEDED — LB 0.97088 ≈ his 0.97101 (2026-06-28)
User pushed: "it should be reproducible — just do it." DID IT on Kaggle (`deotte-repro19`, his exact 19
members + exact recipe logit/C=0.1/5-seed-bag). Result:
| submission | CV | LB |
|---|---|---|
| our 22-member blend | 0.97031 | 0.97057 |
| **Deotte exact 19 + exact recipe** | 0.97021 | **0.97088** |
| Deotte's actual notebook | ? | 0.97101 |

**His recipe IS reproducible — 0.97088 vs his 0.97101 (gap 0.00013 = sub-noise).** The earlier "why not
exactly his" had TWO answers, now both resolved: (1) we were blending a DIFFERENT curated lean-22 set, not
his exact 19; (2) crucially, **his 19-set has a LOWER CV (0.97021) but HIGHER LB (0.97088) than our 22-set
(0.97031 CV / 0.97057 LB)** — so on THIS public slice his "stack-all-19" composition rides the CV→LB
variance more favorably. This is a real, repeatable observation, not a fluke: his exact set is now OUR best
LB too (0.97088, new project best). **Takeaway: the member-SET composition matters for the LB even when CV
is similar; his lean-strong-19 generalizes to the public slice slightly better than our curated-22.**
⚠️ Caveat per CLAUDE.md "trust CV over public LB": his set's CV is actually LOWER, so the 0.97088>0.97057 LB
edge could partly be public-slice luck — but it's now banked as a submission either way.
**NEXT (build on top, per user):** start from his exact 19 (the proven-best LB set) and add OUR decorrelated
members (rawsky GBDTs, the GPU xgb_rawsky3wG) on top — the 19 are the new baseline to beat.

### follow-up blend tests (2026-06-28 PM)
- **`newmembers-blend`** (does dt_xgb3 / GPU xgb lift our 22-set?): ship22 baseline 0.97029; +dt_xgb3 ALONE
  0.97025 (HURTS); +gpuxgb 0.97031; **+both 0.97036** (best, +0.00007 = noise). NOT shipped — it's a
  22-variant and CV doesn't predict LB RANK on this comp (the 19-set has LOWER CV 0.97021 but HIGHER LB
  0.97088). A noise-level CV bump on the weaker-LB family isn't worth a submission slot.
- **`build-on-deotte19`** (add our decorrelated members on top of the LB-champion 19): heavy stacker job
  (per-add 5-seed bags), ran long. DECISION RULE: ship its output ONLY if best CV clears the Deotte19 base
  (0.97021) by a REAL margin (≥~+0.0002), since it's built on the champion 19 so it shares the favorable
  CV→LB behavior. A marginal bump → keep the 0.97088 reproduction as the shipped champion.
- **Champion stays LB 0.97088 (Deotte-19 reproduction)** unless build-on-19 clearly beats it.

### ✅ Goal 3 COLLECTED — GPU XGBoost works; single model 0.96516 (2026-06-28)
`g3-xgb-rawsky3w-gpu` finished in ~24 min (GPU made the 60-trial wide-feature search fast — the user's point
proven). `xgb_rawsky3wG_s42`: tuned (depth 8, lr 0.021, n_est 500, 18 ultra-card cats dropped), **CV balanced
0.96516**. Below our externals (~0.969) as a single — but the blend test (does it DECORRELATE-lift?) is the
real question, deferred to a Kaggle blend (not run locally per the new rule). NEW infra confirmed working:
`train_xgb --gpu` (device=cuda) + `--te-max-card`.

---

## ⭐ BLENDING PROCEDURE — which blend we run (CLARIFIED 2026-06-23)

There are TWO functions in [src/blend.py](src/blend.py); don't confuse them:
- **`blend(names, y)`** = the **honest evaluator**. Fits multinomial logreg (logit-space, C=0.3) on the
  stacked OOF of EXACTLY the member list you give it, nested on the frozen 5 folds. It does NOT select —
  it blends the names handed to it. **This is what produces every reported CV number and the submission.**
- **`greedy_select(pool, y)`** = Caruana forward-selection, a **candidate GENERATOR only**. Ranks subsets
  on ONE subsample-split (fast). Its split-acc **over-promises by ~+0.0005** (saw 0.96978 split → 0.96925
  full-CV), so NEVER trust its number or its stopping point — use it only to suggest a subset to try.

**THE ACTUAL FINAL-SUBMISSION PROCEDURE (what [kaggle_run/final_curate.py](kaggle_run/final_curate.py) does):**
1. Maintain a **MANUAL curated member list** (the 17-strong core + the current best rich/raw anchor).
   The live list is hardcoded in [kaggle_run/write_best_sub.py](kaggle_run/write_best_sub.py).
2. Optionally run `greedy_select` over the whole pool to generate a candidate subset.
3. Score BOTH the manual list and the greedy subset with **`blend()` on FULL data** (the honest CV).
4. **Write whichever scores higher on full-data CV.** So far the **manual list has ALWAYS won**
   (manual 0.96935 > greedy 0.96925) → the headline 0.96935 sub is a MANUAL `blend()`, not greedy.

**TL;DR:** we run a **simple (non-selecting) `blend()` on a manually-curated list** for the real score;
greedy is a side-check we confirm on full data and have never actually shipped. To test a new model:
add it to the manual list, `blend()`, keep it only if full-data CV rises (per the headline test below).

---

## BACKLOG / try-later

> ✅ **DONE (2026-06-23): the `raw` and `raw_sky` isolation experiments + multi-resolution grids.**
> Verdict (both GBDTs): `raw + sky_cell` > `raw` > `rich`; sky-cell TE is the whole signal; multi-resolution
> sky grids decorrelate-and-stack → blend 0.96987. The two stale items below are kept for the rationale
> trail but are no longer "NEXT". See the 2026-06-23 experiment-log entries.

- **⭐⭐ NEXT (open, priority order to chase 0.97 → 0.972 LB-top):**
  1. **Collect + blend the in-flight decorrelation batch:** cat-rawsky, realmlp-rawsky (different learner/net
     on the rawsky basis), xgb-rawskyfine/coarse (multi-resolution on XGB — likely stacks like lgbm did).
  2. **More feature-eng on the TE side** (the proven signal source): TE smoothing sweep, and TARGET-derived
     per-cell aggregations beyond sky_cell — per-cell redshift-mean, per-cell QSO-fraction as explicit cols.
  3. **Heavier tuning of the strong anchors** (lgbm_rawsky family) + tuning the decorrelated members.
  4. Multi-resolution trick applied to cat + nets; maybe a 2nd TE category (e.g. coarse alpha/delta crossed
     with spectral_type). Stay level-1 blend-only + seed-bagging (user's scope).

- _(historical) raw/raw_sky rationale:_ every pre-06-23 OOF used `feature_set="full"` (24 engineered cols);
  the bare-CSV `raw` (10 cols) and `raw_sky` (raw + sky-cell TE) sets proved the engineered colour/interaction
  feats are redundant-to-harmful and the sky-cell TE is the whole gain. `feature_set` now records in sidecars.


- **RealMLP** — Deotte specifically advertised RealMLP for THIS competition (it was his #1 model:
  best CV 0.9544 in his table). We don't have it yet. It's a strong tabular MLP (regularized, with
  good defaults) via the `pytabkit` package — would be a high-value GPU add. Wire a `train_realmlp.py`
  using pytabkit's `RealMLP_TD_Classifier`, kernel pip-installs `pytabkit`. Likely correlates with
  our other nets, so check corr before relying on it — but Deotte rated it top, so worth trying.
- **Logistic-regression stacker** — Deotte also specifically called out an LR stacker for this comp.
  We ALREADY do this: `blend.py` fits multinomial LogisticRegression on stacked OOF, in **logit
  space** (`stack_log()` feeds log-probs) — matching his "convert preds to logits, then LR" recipe.
  ✅ Already implemented; just confirm we keep using logit-space inputs. (Note: user wants level-1
  blend ONLY — no deeper stacking — so this is the final combiner, not a multi-layer stack.)

---

## How to log an experiment

Copy this block, fill it in, newest at the top of the "Experiment log" section:

```
### exp<NN>_<short-name>  —  <date>
- **Model family:** XGBoost / LightGBM / CatBoost / logreg / KNN / MLP / ...
- **Compute:** local-CPU / local-GPU(1650) / kaggle-gpu / kaggle-cpu  (kernel slug if Kaggle)
- **Seed(s):** 42 (+ bag seeds if any)
- **Features:** colours + redshift + is_negative_z + sky + cat-encoding(...)
- **CV accuracy:** 0.xxxxx   (± fold std)   | macro-F1: 0.xxx | STAR→GALAXY miss: x%
- **Public LB:** —  (only if submitted)
- **OOF saved:** oof/oof_<name>.npy ✓ / test_<name>.npy ✓
- **What I changed vs previous:** ...
- **What I learned:** ...   (the point of the whole file)
```

---

## Local leaderboard (top single models by CV accuracy)

| rank | model name | family | CV acc | public LB | OOF saved | notes |
|------|------------|--------|--------|-----------|-----------|-------|
| —    | _(none yet)_ |        |        |           |           | EDA baseline target ≈ 0.96 acc |

_(mirror of `local_leaderboard.md`; keep both in sync. Best single model goes to the top.)_

---

## Blend log (the multinomial-logreg ensemble)

| date | # models in blend | members | CV (balanced) | public LB | sub file |
|------|-------------------|---------|--------|-----------|----------|
| 2026-06-26 | 18 | 12 external (dt_/fa_/lz_) + 6 ours | **0.97011** | **0.97021** | subs/submission.csv |
| 2026-06-25 | 28 | all-ours, balanced blender | 0.96861 | 0.96944 | (metric-corrected) |
| (pre-correction CV numbers were PLAIN accuracy — not comparable) | | | | | |

Rule: a model only enters the blend if its OOF file exists and uses the frozen folds.
Adding a *diverse* model usually helps the blend even if its solo CV is mediocre — that's the
whole reason to build breadth. Record when a diverse-but-weak model still lifts the blend.

---

## Standing reminders (cheap mistakes to not repeat)

- **Folds are frozen** (5×Strat, seed 42). If two OOF files don't align row-for-row, something
  used different folds — stop and fix it before blending.
- **Target/count encoding must be fit inside each fold** (or use CatBoost ordered TE). Out-of-fold
  leakage inflates CV and silently poisons the blend.
- **Keep negative redshift**, add `is_negative_z`. Don't clip the artifacts away.
- **Colours > raw magnitudes.** Adjacent bands collinear (r>0.95).
- **Don't hardcode "z≈0 ⇒ STAR"** — it's only ~54% true.
- **Categorical names are inverted** vs real astronomy (e.g. 'M' is 95% GALAXY). Treat as priors.
- **Kaggle: 5 concurrent CPU kernels OK** (user reverted from the brief 4-cap on 2026-06-22 — 5 is
  fine). Each must still differ (distinct seed *and* distinct slug) or they serialise. Use for
  seed-bagging and family-parallelism. **Also: use GPU when a model is faster on it** (`--gpu`, T4
  pinned) — not nets-only; e.g. xgb/lgbm `device=cuda` can beat CPU on 577k. GPU kernels are a
  SEPARATE pool (~1–2 concurrent) from the 5 CPU, so they don't eat CPU slots.
- **⭐ RAW-FEATURE VERDICT: our engineered features are MOSTLY REDUNDANT (the trees find the same info).**
  xgb_raw_s42 — heavy 150-trial tune on the **10 ORIGINAL CSV columns only** — scored **0.96745**, basically
  matching the full-feature heavy models (xgb_heavy 0.96786) and BEATING xgb_rich (0.96725). And it's STILL
  ~0.995 corr with the pool (vs lgbm_rich 0.9946, xgb_s42 0.9977) — NOT decorrelated. Two big conclusions:
  (1) **Answer to "are our eng features signal or noise?": mostly noise/convenience.** Trees on 10 raw cols
  ≈ trees on 24 engineered cols — colours/interactions are just pre-computed splits the trees would find
  anyway. (2) **So the `rich` gain (+0.0007) came specifically from the SKY-CELL TARGET-ENCODING** (genuinely
  new info derived from the TARGET, which trees can NOT reconstruct from raw features), NOT from the colour/z
  math. That isolates the ONE feature-eng idea that actually mattered. Raw is strong-but-correlated ⇒ won't
  lift the blend (per the headline test), but it's the most INFORMATIVE single experiment of the session.

- **DART KILLED after 4h (xgb DART) — final word: don't bother with XGB DART at this scale.** User
  cancelled r-xgb-dart 4h in; CANCEL_ACKNOWLEDGED, no OOF (fine — lgbm_dart already gave the DART data
  point: 0.964, weakest GBDT). XGB's DART is far slower than LGBM's; not worth a slot for a low-value
  model. If DART is ever wanted again, run it on GPU or with the 300-round cap, and only LGBM's.
- **DART is low-value here — cap rounds, don't wait on it.** DART TRAINING is ~O(rounds^2) (re-weights
  vs a dropped-out subset every iteration), so a 900-round full-data 5-fold ran >1h (tuning finished at
  359s; the rest was the final fit, NOT a bug — logs just go silent between folds). DART solo ~0.9606 is
  WEAKER than rich/standard GBDTs (~0.967), so it won't make the blend. train_xgb now caps DART to 300
  rounds. If a DART job is mid-fit, let it run out (Kaggle 9h limit); don't kill, but don't queue more.
- **Pick the final submission by CV, not public LB.** (Deotte's documented regret.)

---

## Experiment log

_(newest first.)_

### 🔬 2026-06-27 — overnight b3 jobs collected (flat); FOUND the real stacker gap vs Deotte's 0.97101; Kaggle jobs in-flight

**Context:** user asked why Deotte's `gpu-logistic-regression-stacker` hits **LB 0.97101** while ours
(same imported OOFs) sits at **0.97011** (≈ +0.0009). Fetched + read his actual notebook
(`kaggle_run/public_refs/deotte/stacker/`). The gap is the STACKER recipe, not just his base models.

**Overnight b3 jobs (the "own strong model" push) — collected, all FLAT in the blend (as predicted):**
- `cat_rawsky3deep_s42` = **0.96735** (60 trials finished this time — the v2 18000s tune-timeout fix
  worked). But MATCHES the earlier 11-trial run exactly → **CatBoost tuning has PLATEAUED on this
  feature set; 60 trials ≯ 11.** Blend delta −0.00002 (strong-but-correlated, confirms [[next-session-roadmap]]).
- `mlp_rawsky3wDEEP_s42` = **0.96454** (5-seed bag — our best net ever, +0.0002 over untuned). Blend
  delta −0.00004. The decorrelated-net bet did NOT lift either.
- `deep_et_rawsky3w_s42` = 0.95600 (weakest; its **test_*.npy came down 0-bytes/truncated** on the
  slow train connection — re-pull before using).
- `b3-cat-rawsky3w` (wide, 314 cols) was **CANCELLED at the 12h wall** (status CANCEL_ACKNOWLEDGED) —
  tune was fine but the final 5-fold on 314 wide native-cat cols blew the limit → NO output. Relaunched
  leaner as `b3-cat-rawsky3w-lean` (te-max-card 2000, 30 trials).

**⭐ THE FINDING — Deotte's stacker differs from ours in ways that plausibly explain +0.0009. Levers
ranked by likely impact (full teaching in `public_refs/deotte/stacker/` + the per-point why below):**
1. **LOGIT transform** `log(p/(1-p))` clipped ±30 — vs our `log(p)`. His is SYMMETRIC: expands BOTH
   prob tails; our log(p) squashes the HIGH tail (p→1→0) where the near-boundary discriminating signal
   lives. ≈ inverts the base softmax → meta-LR sees the base models' raw internal logits. **Most likely lever.**
2. **STACK ALL ~24 strong members, NO hard selection** — vs our forward/backward-pruned 18. When every
   member is strong (his pool), strong-L2 soft-selection ≥ hard drop (a hard drop discards the small
   independent component a correlated member still carries). Our pruning was right ONLY because our old
   pool had genuinely weak members. (Our own 45-member set scored CV 0.97026 > 18's 0.97011 — evidence he's right.)
3. **5-SEED BAG of the stacker** (seeds 42–46, each its own 5-fold, OOF+test averaged) — bags the META-model
   (≠ base-model seed-bag, which [[blend-lift-principle]] says is useless for the blend). Small free variance win.
4. C=0.1 (vs our 0.3) — stronger L2 for a bigger/more-correlated pool. Adam+1000ep vs lbfgs = SAME
   optimum, just his GPU optimizer; `weight_decay=1/(C·N)` is the C↔wd identity. Ignore.
5. `compute_class_weight('balanced')` per fold ≈ our `class_weight='balanced'`. Same idea ([[metric-was-wrong-balanced-accuracy]]).

**In-flight on Kaggle = a 5-job, 2-AXIS stacker sweep (collect next session). All 4 stackers run the SAME
`src/deotte_stacker.py`; each writes a submission.csv. Axis 1 = transform/config (ablation A/B/C/D), Axis 2
= member pool:**
- **`deotte-stacker-ab`** — `--pool ship18` (lean 18): the clean lever-isolation ablation.
- **`deotte-stacker-strong`** — `--pool strong --min-cv 0.965`: same ablation, mid-size "stack all STRONG".
- **`deotte-stacker-allpool`** — `--pool all` (~133): same ablation, his literal "stack everything".
- **`deotte-stacker-csweep`** — `--pool strong --c-sweep`: sweeps C∈{0.02..3.0} w/ logit+5-seed locked
  (the ablation only tries C∈{0.3,0.1}; a big correlated pool may want lower L2). **Added on a 5th CPU slot.**
- **`b3-cat-rawsky3w-lean`** (CPU) — the wide-cat retry under 12h.
**Runtime check:** one full-data 399-col logreg fit ≈ 2s (timed locally), so even allpool (~45 fold-fits)
≈ 2-3 min; all 4 stackers finish in single-digit minutes. Only `b3-cat-rawsky3w-lean` does real training —
deliberately leaned (te-max-card 2000) to clear the 12h wall. **All jobs end well under 12h.**
DECISION next session: pick the highest-BAC (pool × config × C) cell across the 4 logs; submit its
submission.csv if > 0.97011; if logit/bigger-pool/lower-C win, bake into `src/blend.py` (stack_log + C default).

**Doc fix:** Kaggle wall limit is **12h, not 9h** (corrected in kaggle-cli skill); a job over the wall is
CANCELLED mid-run with NO output. **All compute on Kaggle this session** (user on a train, slow internet,
hot room — no local runs; blends ARE cheap locally [~30s, 1 core] but moved to Kaggle per user request).

### 🏆🏆 2026-06-26 (PM) — CEILING BROKEN + SHIPPED: 18-member blend (ours + public OOFs) → LB 0.97021 (new project best)

**The payoff of the public-OOF import. `oof-search` (v2, after the backward-phase fix) ran the honest
full-data nested-CV `blend()` over the 131-OOF pool and found sets that beat our saturated ceiling:**

| candidate | members | full nested-CV BAL | vs shipped 0.96873 |
|---|---|---|---|
| 45-member (max) | 45 | 0.97026 | +0.00153 |
| **18-member (SHIPPED)** | 18 | **0.97011** | **+0.00138** |
| 4-member (forward) | 4 | 0.96984 | +0.00111 |
| shipped-30 (ours only) | 30 | 0.96875 | — |

**SHIPPED the LEAN 18 (not the 45): -0.00014 vs max = noise, but far leaner + no fa↔dt duplicates** ("ship
the lean set"; [[blending-procedure]]). Members = **12 external (dt_/fa_/lz_) + 6 ours** (cat_rawsky2,
histgb_s1, realmlp_s42, tabm_rawsky2w, xgb_raw, xgb_s42). write_best_sub.py updated; subs/submission.csv =
this set.

🎯 **PUBLIC LB CONFIRMED: 0.97021** (was 0.96944). **+0.00077 LB**, and the **CV↔LB gap is +0.0001 ≈ 0**
(CV 0.97011 → LB 0.97021) — pipeline stays gap-free, CV fully trustworthy. Even the 4-member set (3 external
+ 1 ours) beat our entire 30-model own-blend → confirms how much stronger the external pool is. The thesis
holds end-to-end: our blend was saturated on our OWN ~0.99-corr pool; the cure = decorrelated-AND-strong
members, which other Kagglers PUBLISH (Deotte's exact method). See [[public-oof-datasets]].

**Tooling fixed/added this session (reusable):** subset_search backward-phase bug fixed (bounded start +
inner deadline + SEL_MAX_ITER=150 → 76min→16s); `fetch_logs.py` (pretty-prints Kaggle's raw-JSON logs);
Optuna tuners for ET (`train_classical.tune_forest`) + MLP (`train_mlp.tune_mlp`) so "tune ET/cat/MLP to the
limit" is now just a relaunch (commands in next-session-roadmap).

**NEXT:** the 3 b3 jobs (cat-rawsky3w/3, deep-ET) still running — collect when done, blend into the pool, and
see if our OWN Deotte-scale members lift 0.97021 further. Then deep-tune cat/ET/MLP. Then maybe RealMLP.

**🔧 TWO FIXES while launching the deep-tunes (both reusable):** (1) **TE log-spam** — the per-column TE
insert loop (`frame[c] = enc[c].values`) fired thousands of `DataFrame is highly fragmented` warnings on the
wide cat bank (87 cats→261 TE cols ×3 frames ×5 folds); replaced with a single `pd.concat` (`_apply_te` in
trainer.py) → 0 warnings, also faster. (2) **tune-budget vs OOF timing** — `--tune-timeout 28000` (~7.8h) left
no room for the final 5-fold OOF fit within Kaggle's 9h ⇒ risk of the OOF getting killed = wasted run. Rule:
**tune-timeout ≤ ~18000s (5h) so the final fit has ~4h headroom.** Deep-cat relaunched at 18000s. (User caught
both; cancelled the v1 deep jobs, relaunched clean.)

**⭐ COLLECTED `cat_rawsky3_s42` = 0.96735 — our BEST-EVER OWN single** (rawsky3 feats incl. original-SDSS
priors; +0.0014 over prior-best own cat_rawsky2w 0.96599; STAR-rec 0.969, QSO-rec 0.975) — at only **11 tune
trials** (timeout cut it), so deep-tuning should push it toward the external ~0.968 tier. **BUT it does NOT
lift the shipped 18-member blend** (B: +cat3 −0.00002; C: swap cat_rawsky2→cat_rawsky3 −0.00002 — both flat).
Textbook headline rule: strong-but-CORRELATED (it makes similar errors to the cats/GBDTs already in the blend)
⇒ no lift; a member needs to be decorrelated-AND-decent OR strictly beat the best anchor (the external RealMLPs
~0.969). **⇒ the two goals DIVERGE: cat_rawsky3 is a win for the PUBLISHABLE single, not for the blend. For the
BLEND, the decorrelated gap is a NET (the search reached for fa_nn2 3rd) — so the deep-tuned MLP/RealMLP is the
higher-value blend bet; deep-tuned cat is the higher-value publish bet.**

### ⭐⭐⭐ 2026-06-26 (PM) — "ONE STRONG OWN MODEL" push: Deotte-scale `rawsky3` feats; MLP +0.0018; tuning ET/cat/MLP to the limit

**User's standing goal #1 in motion: build ONE strong, decorrelated-and-ours OOF rivaling the external
~0.969 — via a Deotte-grade feature set + heavy tuning of a few members. Designed carefully (user:
"design > speed"), then launched 4 Kaggle jobs (3 CPU + 1 GPU, user wanted a net member too).**

**Built two new feature sets in `src/data.py` (zero trainer changes — the auto-TE-of-any-category path):**
- **`rawsky3` (~100 eff cols):** rawsky2 + the remaining Deotte-study groups (calc cats with HIS EXACT
  cut points [r-g→{M,G/K,A/F,O/B}, u-r→{Blue,Red}@2.2], q64 quantile crosses, flux/mag-shape stats
  [slope, curvatures, argmin/max], 10 colour pairs + colour-plane polar coords) + **2 NEW OWN ideas**:
  (A) per-sky-cell redshift CONTEXT (`cell_z_mean/std/resid` — continuous analog of our winning sky-cell
  TE; leakage-free, uses z not y) and (B) a cheap kNN-density proxy (`dens_cr` = log1p 4D-bin count).
- **`rawsky3_wide` (~314 eff cols = Deotte-scale):** rawsky3 + a WIDE cat bank — multi-resolution
  q∈{16,64,256} bins on every raw+colour col + crosses at each resolution + artifact-bin crosses +
  **ORIGINAL-SDSS PRIOR features** (the key borrow — see below). 87 cats → ~261 TE cols + 74 numerics.

**📖 CHECKED DEOTTE'S ACTUAL `xgb-v5` SOURCE (not just my study notes) — 3 things it corrected:**
1. **His strongest lever we LACKED = ORIGINAL-SDSS prior features.** `add_original_prior_features` TEs cats
   against the REAL `fedesoriano/stellar-classification-dataset-sdss17` labels (`orig_<cat>_count`,
   `orig_<cat>_prior_{G,Q,S}`) — a 2nd prior from a DIFFERENT (real) dataset → leakage-free w.r.t. our
   folds, and decorrelated. NOW IMPLEMENTED (downloaded the 100k-row original; `config.find_original_csv()`;
   `data.add_original_prior_features()`; calc cats use his thresholds so keys align). Attached to every b3 kernel.
2. **His 370 cols are GAIN-SELECTED** from a larger generated pool, with nested-fold TE (`TE_INNER_SPLITS=7`,
   `TE_SMOOTH=16`) and **`TE_MAX_CARDINALITY=5000`** (drops ultra-high-card cats). → Added a **cardinality
   cap** to `trainer.run_cv` (`te_max_card`; drops cats >N levels before TE — our q256 crosses have 100k+
   cells = mostly prior-noise he excludes too). Verified: drops the 7-8 q256 crosses, keeps the signal.
3. Confirms our balanced sample_weight approach (`USE_CLASS_WEIGHTS=True`, plain argmax, no calibration).

**RESULT SO FAR — `mlp_rawsky3w_s42` = BALANCED 0.96431** (folds 0.9634–0.9650; ~15min GPU). Our MLP went
**0.96250 → 0.96431 (+0.0018)** PURELY from the wider feature set → now our **best net ever** (beats
gandalf_rawsky2 0.96377). **Validates the "our nets are STARVED, not saturated" thesis** (same arch, richer
feats). Collected into the pool (131 OOFs now). Still below the external RealMLP tier (~0.969) as expected
for MLP-vs-RealMLP, but its blend value is decorrelation — and the search showed the blend craves a net.

**⭐ THE oof-search FORWARD RESULT (the headline experiment, from the v1 run before it stalled):** over the
126-OOF pool, top singles are ALL external RealMLPs (`fa_realmlp5` solo-blend split-acc **0.96995**), and
greedy FORWARD built a **4-member set → 0.97154 split-acc** (members: fa_realmlp5 + fa_local_xgb242_drop20 +
fa_nn2 + xgb_rawsky2) vs shipped-30 baseline **0.96844**. That +0.0031 is ~6× the scorer's noise ⇒ **the
strong decorrelated externals decisively break our saturated ceiling.** ⚠️ NOTE `fa_nn2` (a NET, only ~0.966)
picked 3rd, BEFORE many stronger models → the blend wants DIVERSITY OF TYPE (a net), reinforcing goal #1.

**🐛 FIXED a real bug in `src/subset_search.py` (backward phase pathologically slow on big pools):** scoring a
subset costs O(n_members)/fit, so backward-FROM-ALL-130 = one sweep of 130 drop-tests × ~140s = ~5h, and the
time-gate only fired BETWEEN sweeps → it never stopped (ran 76min, 30 evals). Three fixes: (a) backward seeds
from a BOUNDED set (top-45 ∪ forward), not all N; (b) deadline checked INSIDE the sweep; (c) selection scorer
`max_iter=150` (ranking only; lbfgs was hitting 1000 = the 140s/fit). ~6× faster + uncloggable. Relaunched as
**oof-search v2** (the v1 forward insight was already captured, nothing lost). Added `kaggle_run/fetch_logs.py`
(pretty-prints Kaggle's unreadable raw-JSON kernel logs).

**🟡 KNOWN ISSUE — the GBDT/ET/MLP jobs are UNDER-TUNED; next: TUNE THEM TO THE LIMIT (user, 2026-06-26).**
b3-cat-rawsky3 (lean) did only ~11 trials in 2500s because `--tune-timeout 2400` cut it — but Kaggle gives 9h.
b3-cat-rawsky3w (wide) is worse: ~2000s/trial (314 native cats) ⇒ ~1 trial. **The focus is now DEPTH: re-run
cat/ET/MLP with a MUCH higher tune budget (e.g. --tune-timeout 28000 ≈ 7.8h, more trials) to push these three
"own strong model" members to their ceiling.** Relaunch params recorded in next-session-roadmap. The 4 in-flight
jobs (cat-wide, cat-lean, deep-ET-wide, [MLP done]) + oof-search v2 are still running; collect when done:
`collect.py --pull b3-cat-rawsky3w b3-cat-rawsky3 b3-et-rawsky3w` then blend the new members (keep if balanced-CV rises).

### ⭐⭐⭐ 2026-06-26 — IMPORTED 52 PUBLIC OOFs; local search signals a BIG ceiling break (Kaggle search in-flight)

**Executed the saturated-blend cure: imported other Kagglers' public OOFs (the roadmap's #1-2 steps).**
Pool went **84 → 130 OOFs** (+52 external):
- **`fa_*` — `fachri00/ps6e6-stacker` (43 OOFs, the richest source)** via new `kaggle_run/import_fachri_oof.py`
  (two-dir layout `oof/<name>_oof.csv` + `test_pred/<name>_test.csv`, no id col, cols GALAXY,QSO,STAR).
  ALL 43 cleared the ≥0.90 alignment gate. **Many beat our best-ever own single (0.96599):**
  fa_realmlp5 **0.96904**, fa_xgb3 0.96892, fa_yekenot_realmlp 0.96891, fa_realmlp1 0.96881,
  fa_local_realmlp214_richfe 0.96833, fa_omid_flaml 0.96832 … down to fa_local_exp63_cuml_rf_sky_depth22
  0.95047. Hugely diverse families (cat skybins/knn-density/spectral-spatial/OvA, lgbm, realmlp×5,
  ft-transformer, cuml RF, FLAML, tabicl, logreg, nn1/nn2).
- **`lz_*` — `lzsecurity/...` (3 OOFs)** via new `kaggle_run/import_npy_oof.py`. ⚠️ Their OOF is
  AUGMENTED-train (731273 = our 577347 + 153926 original-SDSS rows appended AFTER); the comp rows sit
  FIRST in order, so the importer slices HEAD N_TRAIN and the gate confirms it (tail scores chance 0.333).
  lz_lgb_midnight 0.96537, lz_xgb_midnight 0.96483, lz_cat_midnight 0.96188.
- **`dt_*` — Deotte's 6** were already imported last session (realmlp2 0.96826 etc).
- ⚠️ **5 fa↔dt DUPLICATES** (fachri re-bundled Deotte's): fa_realmlp2_v10/realmlp0_v12/lgbm5_v1/xgb6_v1/
  tabm1_v1 == dt_*. Don't double-count in the final blend; prefer one copy.

**EARLY SIGNAL (local subset-search forward pass, fast single-split scorer):** the greedy FORWARD selected
just **4 members → split-acc 0.97156**, vs shipped-30 baseline **0.96845** (+0.0031). That gap is ~6× the
split-scorer's known ~+0.0005 over-promise ⇒ **the strong, decorrelated externals decisively break our
saturated ~0.9687 ceiling.** This is exactly the decorrelated-AND-strong member the blend has lacked since
the metric correction (textbook headline rule: a strictly-stronger anchor lifts even at high corr).

**⚠️ PROCESS NOTE (user reminder):** I started the full subset search LOCALLY — wrong, the hard rule is ALL
training/search on Kaggle (the laptop is old + the room was hot). KILLED it after the forward-pass signal.
**The honest full-data nested-CV validation + final member list + submission is now running ON KAGGLE**
(kernel `oof-search`, `python -m src.subset_search`). Search script gained 30s heartbeats + per-step
forward/backward logs + a warnings filter (the ConvergenceWarning flood had buried the real output).

**Persisted for Kaggle:** versioned the **OOF dataset** (`stellar-s6e6-oof`) with all 52 externals (1.2GB,
126 models) and the **workspace dataset** with `src/config.py` (flat-OOF discovery: also accept input dirs
that directly hold `oof_*.npy`, since the OOF dataset stages files flat) + the updated `src/subset_search.py`.
**COLLECT NEXT:** `collect.py --pull oof-search` → read `subset_search_result.json` + `submission.csv`; if
the best full-CV set beats shipped 0.96873, update write_best_sub.py member list and submit. New importers:
`import_fachri_oof.py`, `import_npy_oof.py`; catalog updated in `kaggle_run/public_refs/PUBLIC_OOF_CATALOG.md`.

> ⏳⏳ **FETCH FIRST NEXT SESSION — 7 weighted jobs were RUNNING at session close (2026-06-25 PM).**
> All 7 Kaggle slots were full and in-flight when we quit. Pull them, refresh the board, then re-derive
> the blend. ⚠️ But see the re-blend entry below — **the level-1 blend is FULLY SATURATED** (the 9-twin
> weighted-SWAP gained +0.00001 = noise). Do NOT expect a new submission from more weighted twins.
>
> ```
> python kaggle_run/collect.py --pull w-lgbm-rich2 w-xgb-rich w-cat-rawsky w-lgbm-raw \
>     w-histgb w-tabm-rich w-ftt-rich
> ```
> - **5 CPU (weighted GBDT/classical retrains, NEW bases):** `w-lgbm-rich` (lgbm rich → OOF
>   `lgbm_richw_s42`), `w-xgb-rich` (`xgb_richw`), `w-cat-rawsky` (`cat_rawskyw`), `w-lgbm-raw`
>   (`lgbm_rawwt`), `w-histgb` (`histgb_rawskyw`).
> - **2 GPU (weighted nets on the COLOUR-RICH basis — a decorrelation probe vs the rawsky2 nets):**
>   `w-tabm-rich` (`tabm_richw`), `w-ftt-rich` (`ftt_richw`).
> - ⚠️ Dead slug note: the first `w-lgbm-rich` push half-failed (Kaggle 404s status, rejects re-push) —
>   relaunched as **`w-lgbm-rich2`**. Pull rich2, not the poisoned `w-lgbm-rich`.
>
> After pulling: `refresh_balanced.py --write`, then re-blend. The real lever now is a
> DECORRELATED-and-strong new signal (the rich-basis nets are the only real decorrelation BET in this
> batch), NOT more weighted twins. If even those are flat → move to feature-eng (rawsky3 / Deotte TE).

### ⭐⭐⭐ 2026-06-25 (PM) — THE REAL LEVER FOUND: import other Kagglers' PUBLIC OOFs (Deotte's are STRONGER than ours)

**User's strategic insight + the session's biggest find.** The blend is saturated on OUR ~0.99-corr
models; the cure is a decorrelated-AND-strong member — and we don't have to TRAIN one. **Other Kagglers
PUBLISH their OOF+test preds as public Kaggle datasets, and Deotte's stacker notebook
(`cdeotte/gpu-logistic-regression-stacker`) does EXACTLY our method** (multinomial logreg on stacked
raw OOF, no calibration — confirms blend.py is right) and lists many contributors to pull from.

**Imported Deotte's 6 (`kaggle_run/import_deotte_oof.py`, validated via argmax-balanced-acc alignment gate):**
| model | BAL-acc | vs our best single (cat_rawsky2w 0.96599) |
|---|---|---|
| dt_realmlp2 | **0.96826** | **+0.0023** |
| dt_realmlp0 | 0.96817 | +0.0022 |
| dt_lgbm5 | 0.96816 | +0.0022 |
| dt_tabm0 | 0.96518 | −0.0008 |
| dt_tabm1 | 0.96101 | (his less-balanced) |
| dt_xgb6 | 0.96094 | (his less-balanced) |

His top-3 are EACH stronger than ANYTHING we've trained, from a different ~370-col balanced-TE pipeline
→ corr to ours ~0.985-0.992 (realmlps most decorrelated). **Per the headline rule (a strictly-stronger
anchor lifts even at high corr), these should break the ceiling.** The decisive blend test
(`kaggle_run/test_deotte_blend.py`: shipped-30 vs +Deotte-strong-3 vs +all-6 vs Deotte-alone) was
STARTED but the user stopped it for a walk — **RUN IT FIRST NEXT SESSION** (~70 min, 5 nested-CV blends).

**MORE public OOF pools discovered (import next, huge decorrelated breadth):**
- ⭐ `fachri00/ps6e6-stacker` (520MB) — ~20+ diverse OOFs as CSV: cat w/ many feat-eng variants
  (skybins, knn-density, spectral-spatial, one-vs-rest), lgbm, realmlp (richfe/fixedcats), ft-transformer
  lite, cuml RF. The richest single source.
- `lzsecurity/s6e6-high-scoring-base-model-oof-predictions` — cat/lgb/xgb "midnight", already .npy.
- Deotte's notebook also names per-contributor datasets (yekenot RealMLP, donmarch14 TabM/XGB/Cat,
  nawfeelrahman RealMLP, omid LGBM, kirill0212 XGB/TabM) — follow the notebook links for slugs.

**Importer notes (reusable):** handles 3 layouts — id-col (sort+reindex; Deotte OFFSETS test ids by
N_TRAIN), no-id (assume train order), and FLATTENED (tabm0 = one col, 3N rows). Alignment gate =
balanced-acc ≥0.90 (misaligned scores ~0.33). See memory [[public-oof-datasets]].

### 2026-06-25 (PM) — blend is FULLY SATURATED: 9-twin weighted-SWAP gains +0.00001 (noise)

**Second re-blend, now with 17 weighted twins available (9 new GBDTs/nets collected this session:
cat_rawsky2w, lgbm_rawskyfinew, xgb_rawsky2w, lgbm_rawsky2finew, lgbm_rawskycoarsew, ftt_rawsky2w,
cnn1d_rawsky2w + the earlier 8).** `reblend_weighted2.py`, honest full-data nested-CV balanced acc:

| blend | members | BAL-CV | Δ vs shipped |
|---|---|---|---|
| A: shipped blend C | 30 | 0.96873 | — |
| B: FULL weighted-SWAP (all twins) | 30 | **0.96869** | **−0.00004** |
| C: B + 2 extra weighted anchors | 32 | **0.96874** | **+0.00001** |

**VERDICT: the level-1 blend is at its structural ceiling. Did NOT ship** — +0.00001 is noise and C
adds 2 members for nothing; B actually regressed. The collected weighted nets jumped a LOT per-model
(weighted ftt 0.94329→0.96140 = **+0.0181**, cnn1d→0.95689), yet the blend is unmoved because every new
weighted twin is ~0.99 correlated with a member already present — the meta-logreg already extracted that
minority-recall signal from the correlated pool. **This is the same ~0.9687 ceiling, now triple-confirmed
(pre-correction plain, first 6-twin swap +0.00012, this 9-twin swap +0.00001).** Shipped blend C
(0.96873, LB 0.96944) STANDS.

**⇒ The systematic "retrain everything weighted" priority has hit diminishing returns AT THE BLEND.**
Per-model weighting was the right call (huge solo gains, and it's why our LB matches CV now), but
swapping correlated twins into a saturated logreg is done. The ONLY remaining lever is a
**decorrelated-AND-strong NEW member**: feature-eng breadth (rawsky3 / Deotte balanced-TE ~370 cols) or
a genuinely different model/basis. Launched 7 more weighted retrains on NEW bases (rich/raw + rich-basis
nets) — the rich-basis nets are the one real decorrelation bet; if they're flat too, pivot fully to
feature-eng.

### 2026-06-25 — RE-BLEND with first weighted models: weighted-SWAP wins but blend ceiling barely moves

First honest full-data nested-CV re-blend after 6 weighted models landed (`reblend_weighted.py`):

| blend | members | BAL-CV | note |
|---|---|---|---|
| A: shipped (all unweighted) | 28 | 0.96861 | reproduces the LB-0.96944 baseline EXACTLY ✓ (blend is deterministic) |
| B: shipped + 6 weighted APPENDED | 34 | 0.96869 | +0.00008 — appending near-duplicates barely helps |
| **C: weighted-SWAP (twins replaced)** | **30** | **0.96873** | **+0.00012, and LEANEST** — new best, shipped |

**C wins and is the new submission** (`write_best_sub.py` updated to the swap recipe). Swapping each
unweighted twin for its weighted version beats appending them (replacing a member with a stronger
version of itself > diluting with a near-duplicate — the headline blend test).

**BUT the honest read: the level-1 blend is STILL structurally saturated.** Per-MODEL weighting gains
are large (weighted MLP +0.0156, TabM +0.0169, GBDTs +0.005-0.008) yet the BLEND moved only +0.00012,
because the weighted GBDTs are ~0.99 correlated with their unweighted twins — the blend already
extracted that signal. This is the SAME ceiling we hit pre-correction (~0.9688 plain ≈ 0.9687 balanced
now). The minority-recall wins live INSIDE each model's OOF, but the meta-logreg with class_weight
already recovers most of it from the correlated pool. Confirms: to break the ceiling we'd need a
DECORRELATED-and-strong new signal (feature-eng / a genuinely different model), not more weighted twins.
Tabm_rawsky2w=0.96193 / tabm_rawskyw=0.95636 collected (TabM-weighting validated like MLP). Board now
has 8 weighted models; blend-history table updated.

### 2026-06-25 — codebase audit: plain-CV → balanced-CV conversion (verdict: core CLEAN, fixed 5 cosmetic drifts)

Full sweep of `src/`, `models/`, `kaggle_run/` for any leftover PLAIN-accuracy logic after the metric
correction. **Verdict: the SCORING/DECISION path is fully balanced-correct; the only issues found were
cosmetic logging + one stale doc line.** Details:

- ✅ **`src/trainer.py`** — `run_cv` + `score_one_split` both default `use_sample_weights=True`, train
  with balanced weights, and return/headline **balanced** accuracy. Tuning objective is balanced.
- ✅ **`src/blend.py`** — `blend()`, `greedy_select()`, `_fast_score()` all use `class_weight='balanced'`
  + score balanced accuracy. Headline `cv_bacc`.
- ✅ **`kaggle_run/refresh_balanced.py`** — RECOMPUTES balanced acc from the OOF arrays directly (doesn't
  trust sidecars), so the live leaderboard is correct regardless of any sidecar field-naming drift.
- ✅ **GBDT internal `loss_function`/`eval_metric`** (`MultiClass`/`multi_logloss`/`mlogloss`) are the
  proper-scoring TRAINING loss — correct to leave; balanced acc enters via sample_weight + outer scoring.
- 🔧 **FIXED (cosmetic, no effect on any number):**
  1. `LEARNINGS.md` header line 8 still said "Metric = **accuracy**" → corrected to BALANCED accuracy.
  2-4. `train_xgb/lgbm/cat` tune logs printed "best subsample CV acc" → "best subsample BALANCED acc".
  5. `kaggle_run/bag_seeds.py` reported + saved **plain** accuracy → now headlines balanced acc (keeps
     plain as secondary, writes `cv_bacc`/`cv_acc_plain` sidecar like the GBDT trainers).
- ⚠️ **Known-benign naming drift (NOT fixed, documented):** most trainers' `save_oof(cv_acc=...)` field
  now holds BALANCED acc despite the `cv_acc` name (only `train_xgb` writes the richer `cv_bacc` +
  `cv_acc_plain`). Harmless because refresh_balanced recomputes from arrays; left as-is to avoid churn.

### 2026-06-25 — weighted MLP WORKS (+0.0156); collected 3 jobs; studied Deotte's RealMLP weighting

**Collected 3 completed weighted kernels (4 GBDTs still running):**

| model | feats | BAL-acc | STAR-rec | vs unweighted twin |
|---|---|---|---|---|
| lgbm_rawsky2w_s42 | rawsky2 | **0.96456** | 0.9661 | +0.00664 (new #1 weighted) |
| mlp_rawsky2w_s42 | rawsky2 | **0.96250** | **0.9679** | mlp_s42 0.9469 → **+0.0156** |
| mlp_rawskyw_s42 | raw_sky | 0.95649 | 0.9596 | (raw_sky basis) |

**⭐ The net loss-weighting wire is VALIDATED.** The weighted MLP jumped **+0.0156 balanced**
(0.9469 → 0.9625) and now has the HIGHEST STAR-recall of any model (0.9679). The wired
`(per_row*w).sum()/w.sum()` CE is doing exactly what it should: trading a little GALAXY recall for a
lot of STAR/QSO recall — which is precisely what balanced accuracy rewards. The WEIGHTED board now has
6 models; all show STAR-rec ~0.966-0.968 vs ~0.927 for their unweighted twins. Leaderboard refreshed,
dataset re-versioned with the weighted-net code.

**📖 Studied Deotte's `realmlp-v5-for-s6e6` to see how HE weights for balanced accuracy.** Key finding:
he reimplemented `RealMLP_TD_Classifier` FROM SCRATCH (not pytabkit) precisely to expose loss knobs
(confirms pytabkit's `.fit()` can't take sample_weight — why our train_realmlp stays unwired). He has 4
imbalance knobs but for the final sub uses only ONE:
- `class_weight_power=0.0` (classic balanced sample_weight = **OFF** — the exact thing we just wired!)
- `sample_weight_power=0.0` (balanced resampling OFF), `focal_gamma=0.0` (focal OFF)
- `loss_prior_power=1.075` ✅ — multiplies predicted probs by `(class_count_norm)^1.075`, renormalizes,
  THEN label-smoothed CE. This shifts the implied PRIOR toward rare classes (power>1 ⇒ slight
  over-correction) rather than reweighting gradients. Plus `ls_eps=0.04` label-smoothing, EMA weights
  (≈0.9979), 6 epochs flat-cos, eval/early-stop on `balanced_accuracy_score`.

**Takeaway:** our simple class-weighting = his `class_weight_power=1.0` path (he set it to 0.0), yet it
clearly WORKS for us (+0.0156). His `loss_prior_power` is a softer, tunable REFINEMENT — a strong
candidate IF we ever build a proper from-scratch RealMLP, but NOT a prerequisite. Captured in memory
`deotte-net-weighting-loss-prior`.

### 2026-06-25 — wired balanced sample_weight into the NET losses (4 of 6 done); slots all full

**Context:** the metric-correction (entry below) made every model train with balanced `sample_weight`
by default, BUT the neural trainers silently IGNORED it — `run_cv` passed `sw` into their `fit_predict`
and each net dropped it on the floor (a `# NOTE: not yet wired` comment). So every net OOF was still
effectively UNWEIGHTED on a balanced-accuracy metric — dead weight for the weighted blend. Fixed the
ones that are a clean one-liner.

**What changed — net loss-weighting status (the authoritative table; mirror of the per-file comments):**

| trainer | training | wired? | how |
|---|---|---|---|
| train_mlp | hand-rolled torch loop | ✅ YES | `CrossEntropyLoss(reduction='none')`, per-row × weight, ÷ batch weight-sum |
| train_tabm | hand-rolled torch loop | ✅ YES | same; weight `repeat_interleave(k)` to match the k replicated member-rows |
| train_cnn1d | hand-rolled torch loop | ✅ YES | same one-liner as mlp |
| train_ftt | hand-rolled torch loop | ✅ YES | same one-liner as mlp |
| train_realmlp | pytabkit `.fit(X,y)` | ❌ NO | pytabkit `RealMLP_TD_Classifier.fit` has NO `sample_weight` arg; needs its low-level custom-loss API |
| train_tabnet | pytorch-tabnet `.fit()` | ❌ NO | `.fit(weights=…)` exists (1=auto-balance / per-class dict) — library-specific; low priority (saturated/weak) |
| train_pytorch_tabular | pytorch_tabular cfg | ❌ NO | needs weighted sampler / custom loss via config; low priority |

(GBDTs xgb/lgbm/cat = native `weight=`; classical/linear = sklearn `sample_weight=` — all ✅ already.)

**The weighting recipe (identical across the 4 wired nets):** normalise by the batch weight-sum
`(per_row*w).sum()/w.sum()` rather than `.mean()`, so the gradient magnitude (≈ effective LR) is
unchanged vs the unweighted run — only the per-class emphasis shifts. Smoke-tested all 4 on 5k rows /
1 epoch locally (loss path runs, minority recall lifts); the scores are noise at that scale (logic
check only). Also added `--features`/`--suffix` to train_mlp + train_tabm so weighted nets can run on
the strong `raw_sky`/`rawsky2` bases and save a `weighted:true` sidecar.

**TODO (left undone, deliberately):** wire RealMLP (its low-level loss API) and tabnet/pytorch_tabular
if they ever matter for the blend. Low priority: per the metric-correction order, nets are AFTER the
GBDTs, and ftt/tabnet are already saturated/weak. RealMLP is the one worth doing (Deotte's #1) IF a
weighted GBDT blend plateaus and we need decorrelated net strength.

**Slots:** launched all 7 Kaggle slots full — 5 CPU GBDT weighted retrains (cat/lgbm-rawsky2 already
in-flight + new lgbm-rawskyfine, xgb-rawsky2, lgbm-rawsky2fine) and 2 GPU weighted MLPs (raw_sky,
rawsky2). Also COLLECTED 2 completed weighted GBDTs idle from last session: **xgb_rawskyw_s42=0.96450**
and **lgbm_rawskyw_s42=0.96407** balanced — both new top-weighted models (beat xgb_rawsky2coarsew 0.96354).
NOT yet re-blended / leaderboard not yet refreshed — do after the running jobs land (one consolidated update).

### 🛑🛑🛑 2026-06-25 — THE METRIC WAS WRONG ALL ALONG: comp scores BALANCED accuracy, not plain

**The single most important entry in this file. We optimised the WRONG METRIC for the entire project.**
The competition page states: *"Submissions are evaluated on **balanced accuracy** between the predicted
class and observed target."* Balanced accuracy = unweighted mean of per-class recall — STAR (14%) and QSO
(20%) count EQUALLY to GALAXY (65%). We optimised **plain** accuracy (CLAUDE.md even said so in bold), which
over-rewards the majority class. Caught when the user noticed Deotte's `xgb-v5-for-s6e6` reports OOF 0.96770
yet scores 0.96801 LB (near-zero gap), while our "0.97040" OOF scored only 0.96033 LB.

**HOW THE CONFUSION RESOLVED (two things, opposite directions):**
1. **His 0.96770 is BALANCED accuracy; our 0.97040 was PLAIN.** Different metrics — we compared apples to
   oranges. Our cat_rawsky2 is plain 0.96968 but **balanced 0.95880**. On the SAME metric his model is
   ~0.009 BETTER than ours, not worse. No paradox: the better model scores better on LB.
2. **His OOF↔LB gap is ~0 (honest CV); ours looked like ~0.010** — but that "gap" was an ARTIFACT of
   comparing plain-CV to balanced-LB. Our balanced-OOF (~0.959) vs our LB (0.96033) is ALSO near-zero/positive.
   **Our CV was honest all along; we were reading it on the wrong axis.** The whole "constant train/test
   offset" mystery from 2026-06-23 dissolves — there is no mysterious gap.

**WHAT DEOTTE DOES (checked his saved xgb-v5 source, the specialist's answer):** `USE_CLASS_WEIGHTS=True`,
`sample_weight = n/(n_classes*class_count)` (= sklearn 'balanced') applied to BOTH train and eval set; custom
`balanced_error_metric = 1 - balanced_accuracy_score` as the xgb eval_metric (drives early stopping);
objective stays `multi:softprob`; **final prediction is plain `argmax` — NO threshold tuning, NO calibration.**
The class weighting does ALL the work. So the correct way to optimise balanced accuracy is INSIDE training
(weights), not a post-hoc threshold hack. (User's instinct was right to make me check before adding hacks.)

**THE FIX (this session — "full re-baseline, everything at once"):**
- **trainer.py:** `balanced_weights(y)` (sklearn 'balanced'); `run_cv`/`score_one_split` now train each fold
  WEIGHTED by default (`use_sample_weights=True`) and report **balanced accuracy** as the headline (plain acc
  + macro-F1 kept as secondary). `model_fn` signature gained a `sample_weight` arg.
- **All GBDTs wired properly:** xgb `DMatrix(weight=)`, lgbm `Dataset(weight=)`, cat `Pool(weight=)`.
  classical/linear pass `sample_weight` to bare-estimator `.fit()` (skip for scaled Pipelines). **Nets accept
  the arg but DON'T yet weight the loss** — deferred to a dedicated net retrain wave (Tier-2, not the lever).
- **blend.py:** meta-logreg now `class_weight='balanced'`, CV reported as balanced accuracy; `_fast_score`
  (greedy) likewise. **refresh.py** re-scores every OOF LIVE on balanced accuracy (old sidecars stored plain
  under `cv_acc`; recomputing avoids mixing metrics in one table).
- **Docs:** CLAUDE.md metric row + hard-rule #2 + a 🛑 banner; local_leaderboard.md banner; this entry.

**⭐ PROOF THE LEVER IS HUGE (single-split, full-data, raw_sky lgbm, 300 rounds):**
| | balanced acc | plain acc |
|---|---|---|
| unweighted (old way) | 0.95432 | 0.96699 |
| **weighted (corrected)** | **0.96464** | 0.96038 |

**Balanced weighting = +0.0103 balanced accuracy from ONE LINE (`weight=sample_weight`)** — larger than the
ENTIRE multi-session plain-accuracy journey (~+0.003). Costs −0.0066 plain acc, which we no longer care about.
This is the highest-value change in the project's history.

**WHAT SURVIVES vs WHAT DOESN'T:**
- ✅ Survives: all OOF probability matrices (reusable), all infra, and the model ORDERING (balanced vs plain
  rank ±1-4 places; cat_rawsky2 is #1 on BOTH; re-scored top-20 on balanced acc barely reshuffles).
- ❌ Must be re-derived: every absolute CV number, every "lifts-the-blend" verdict, every tuning target —
  all were judged on plain accuracy. The blend member list may change once base models are retrained weighted.
- ⚠️ The existing OOF were all trained UNWEIGHTED, so re-scoring them on balanced acc (≈0.959 for the blend)
  UNDERSTATES what they'll do once RETRAINED weighted (the +0.010 lever applies to every model).

**SHIPPED + LB-CONFIRMED:** re-derived the curated blend on balanced accuracy from existing (UNWEIGHTED) OOF
with the balanced blender → 28-member, balanced-CV **0.96861**, and submitted:
| submission | balanced CV | public LB | gap |
|---|---|---|---|
| old plain-acc blend (AM) | — | 0.96033 | — |
| **METRIC-CORRECTED blend** (same OOF, balanced blender) | 0.96861 | **0.96944** | **−0.0008** |

🎯 **A ONE-LINE blender fix (`class_weight='balanced'`), ZERO retraining, jumped public LB 0.96033 → 0.96944
(+0.0091).** And the **OOF↔LB gap is now ≈0 (−0.0008, slightly POSITIVE)** — matches Deotte's gap-free profile,
dissolving the old "0.010 gap" mystery (it was 100% the plain-vs-balanced mismatch). CV now predicts LB almost
exactly ⇒ CV-selection is trustworthy on the real metric. The balanced blender also shifted the class mix
(STAR 14.3%→15.9%, GALAXY 65.5%→63.3%) and recovered STAR recall ~0.93→0.97 — exactly what the metric rewards.

**NEXT (running):** 5 WEIGHTED-base retrain kernels launched (`w-cat-rawsky2`, `w-lgbm-rawsky2`,
`w-xgb-rawsky2coarse`, `w-lgbm-rawsky`, `w-xgb-rawsky`; `...w` suffixes so they coexist with the unweighted
OOF for a clean A/B). Each base model should gain ~+0.010 balanced (per the A/B), compounding on top of 0.96944.
Collect + blend the weighted set next; keep if balanced-CV rises. Then: weight the NET losses in their retrain
wave, and a Deotte-style balanced TE feature push (rawsky3) matters even more now (his gap-free LB = weights + 370 cols).

### ⭐⭐⭐ 2026-06-24 — FEATURE-ENG PUSH WORKED: broke 0.97000 → 0.97040 via `rawsky2` (NEW SIGNAL)
> ⚠️ **All CV numbers in this and every earlier entry are PLAIN accuracy — the WRONG metric.** See the
> 2026-06-25 metric-correction entry above. Relabel mentally; do not trust these as competition-metric scores.

> ⏳ **FETCH FIRST NEXT SESSION — `b-cat-rawsky2` was still RUNNING at session close** (it stalled at
> iteration ~13 then refit, so it ran long; CatBoost with ~5 high-cardinality native artifact cats is slow).
> Pull it before anything else:
> `python kaggle_run/collect.py --pull b-cat-rawsky2`
> Then test whether it lifts the 0.97040 blend (it's a DIFFERENT LEARNER on the rawsky2 basis — native
> ordered-TE of the artifact cats vs the GBDTs' smoothed TE — so it may add as a decorrelated body, the way
> `cat_rawsky` earned a blend seat before). Add `cat_rawsky2_s42` to the manual list in write_best_sub.py and
> re-`blend()`; keep only if full-CV rises. (The other 5 rawsky2 kernels are already collected + blended.)

**The phase the project deferred for 3 sessions: the ONE legit lever left for 0.972 = Deotte-style
feature BREADTH (per public_refs/DEOTTE_ANALYSIS.md).** Decorrelation is exhausted on the rawsky basis;
the score now moves only by ADDING NEW SIGNAL. Our own data already told us where it lives — TARGET-ENCODED
categoricals (the sky-cell TE was the whole prior gain). Deotte's recipe is exactly that insight at scale.
**And it delivered the first STRENGTH-driven blend gain in 3 sessions — see RESULTS at the bottom of this entry.**

**⭐ RESULTS (collected same day, 5 of 6 kernels done; cat still running):**
- **New #1 single in the project: `lgbm_rawsky2_s42` = 0.96918** (beats old #1 lgbm_rawsky_bag 0.96893 by
  +0.00025). `xgb_rawsky2coarse` = 0.96917 (a multi-res VARIANT also beats the old #1!), xgb_rawsky2 0.96894,
  lgbm_rawsky2fine 0.96890, gandalf_rawsky2 0.96377 (best new-arch net we have, still weak like all our nets).
- **BLEND BROKE 0.97000 → 0.97040 (+0.00040), new project best.** Every rawsky2 GBDT lifts the 26-member
  0.97000 baseline: +lgbm_rawsky2 0.97029, +xgb_rawsky2 0.97030, **+xgb_rawsky2coarse 0.97040**, +lgbm_rawsky2fine
  0.97034. **Textbook headline rule: a STRONGER ANCHOR ON A GENUINELY NEW BASIS lifts even at high corr.**
- **The 4 rawsky2 GBDTs are INTERCHANGEABLE in the blend** — xgb_rawsky2coarse ALONE gives the full +0.00040;
  adding the other 3 doesn't beat it (all-4-GBDTs = 0.97040, same). They share the new basis's error pattern
  → one strong one captures the gain, the rest are ballast. Blend re-SATURATES at 0.97040, just higher.
- **gandalf_rawsky2 FLAT** (+0.00001 alone; all-5-incl-gandalf = 0.97043, +0.00003 jointly = noise). Confirms
  the standing "nets are saturated" finding — even a NEW architecture on the NEW basis doesn't decorrelate enough.
- **SHIPPED the LEAN +1: 27 members = 26-member set + xgb_rawsky2coarse, CV 0.97040** (not the 31-member
  0.97043 — +0.00003 of likely-noise isn't worth 4 correlated members + a weak net; "most members are ballast").
  subs/submission.csv + write_best_sub.py updated. **Test: kaggle_run/test_rawsky2_blend.py.**
- **The lesson that matters:** this is the payoff of the user's bet ("test the FULL Deotte list, don't pre-judge").
  rawsky2 = only the 3 HIGH-CONFIDENCE groups and it ALREADY broke the ceiling via STRENGTH (not decorrelation).
  ⇒ `rawsky3` (the MAYBE/SKIP groups: calc cats, quantile crosses, flux/mag-shape, colour crosses) is well worth
  running — if 3 groups bought +0.00040, the rest may buy more. STILL PENDING: collect `b-cat-rawsky2`
  (different learner on rawsky2 — may add as a decorrelated body) + then launch rawsky3.

- **Did the teaching session the user asked for (2026-06-23 TODO in DEOTTE_ANALYSIS.md).** Side-by-side
  "his feature → does it help HERE → why", with the key counter-intuitive lesson: **feature breadth pays
  MORE on SYNTHETIC data, not less** — generators leave two fingerprints real data lacks: (a) quantization
  artifacts the `floor()`-bin cats exploit, (b) reconstructible label rules (his `spectral_type_calc` re-derives
  the synthetic priors from magnitudes). PRIORITY labels (try-first order, NOT confidence): TAKE distmod/absmag,
  sky-3D-vector, artifact-floor-bins; MAYBE flux/mag-shape; SKIP-FOR-NOW colour pairs.
- **Built 8 publication-style EDA plots, one per feature GROUP** → `eda/feature_groups/*.png` (new script
  `eda/feature_group_plots.py`, uses the existing stellar_style design system). Each carries a TAKE/MAYBE/SKIP
  label. The 3 lean-batch TAKEs show clear class separation: distmod isolates STAR (z≈0 spike), the RA-ring
  shows QSO fraction varying smoothly AROUND the circle (the α-wrap our linear bins break), and
  `floor(alpha)`/`floor(z*10)` bins swing far from the class prior (the generator grid is real).
- **⚠️ THE VERDICTS ARE PRIORITY HYPOTHESES, NOT CONCLUSIONS (user's correction, 2026-06-24).** The plots
  show solo (mostly 1D) separation, which ranks what to try FIRST but does NOT prove a SKIP/MAYBE group is
  useless — weak-solo features can still help via INTERACTIONS, via TARGET-ENCODING their bins/crosses, or by
  DECORRELATING the blend (project thesis: blend-value ≠ solo-strength; knn/logreg were weakest solo yet
  lifted the blend most). The colour SKIP means only "redundant for GBDTs that already see raw mags at one
  config (rawsky>rich)" — NOT proven useless for linear/net members or when colours are crossed+TE'd.
  **ONLY OOF-CV decides.** ⇒ we STILL intend to run the FULL Deotte feature list through CV later
  (a `rawsky3` batch), INCLUDING the MAYBE/SKIP groups — `rawsky2` is just the high-confidence SUBSET to
  test first, not a claim the rest don't matter.
- **Built `feature_set="rawsky2"`** in src/data.py = proven `raw_sky` basis + the 3 TAKEs: (4) absolute-mag
  proxies `distmod=5log10|z|`, `mag-distmod` per band; (5) sky 3D unit vector `sky_x/y/z` + `z×sky`; (6) a bank
  of 7 ARTIFACT floor-bin categoricals (art_alpha1/delta1/z_t/z_h/ug_h/gr_h/r1). NO colour math in THIS subset
  (deprioritized, NOT proven worthless — colours/crosses still get a CV test in `rawsky3`).
  **Zero trainer changes needed** — the harness already auto-detects EVERY extra `category` col, TEs them all
  in-fold (leakage-safe `TargetEncoderCV(CAT_COLS+extra_cats)`), and drops the raw strings. So adding TE'd cats
  = just emit them as `category` dtype in build_features. (This generality was already there for `sky_cell`.)
- **Smoke test PASSED** (20k-sample 5-fold, untuned defaults): 0.95915, clean confusion matrix, all 10 cats
  TE'd without crash. (Full-data tuned `lgbm_rawsky` is 0.96874; small+untuned always lower — path is sound.)
- **LAUNCHED 6 kernels total (the 2 anchors + a 4-job parallel batch filling idle slots, user's call):**
  - **Anchors (heavy, 100/100k/top-5):** `b-lgbm-rawsky2`, `b-xgb-rawsky2` — meant as blend ANCHORS.
  - **CPU parallel batch:** `b-cat-rawsky2` (CatBoost heavy 80-trial — DIFFERENT LEARNER on the new basis;
    its native ordered-TE encodes the artifact cats a different way than the GBDTs' smoothed TE → decorrelation
    candidate, like cat_rawsky earned a seat before), `b-xgb-rawsky2coarse` (18×18) + `b-lgbm-rawsky2fine`
    (72×72) — the proven multi-RESOLUTION decorrelation trick (40-trial, lighter — it's a decorrelation not a
    strength lever) applied to the new basis; on plain raw_sky the 3 grid resolutions stacked +0.00024.
  - **GPU:** `b-gandalf-rawsky2` — GANDALF gated net (pytorch_tabular, pip+T4) on rawsky2. Untried ARCHITECTURE
    = new error surface (the roadmap's pick); the new TE'd basis = new signal. Best shot at a
    decorrelated-AND-decent net (our prior nets all saturated ~0.99 corr).
  - **Added `rawsky2_fine`/`rawsky2_coarse`** to data.py (parameterize ONLY the sky_cell grid divisor, like
    raw_sky_fine/coarse). **Fixed `train_pytorch_tabular.py`:** added `--features`/`--suffix` (was hardcoded
    full + no suffix → would collide) and turned TE ON for non-full feature sets so the net consumes the TE'd
    artifact-bin signal as NUMERICS (art_alpha1 has ~274 levels — useless as a raw embedding). The 2 base
    CAT_COLS still pass native to the library. Smoke-tested lgbm rawsky2/fine/coarse locally (pass); cat too
    slow to smoke locally (high-card native cats) but its keep_extra_cats path is unchanged from prod cat_rawsky.
  Workspace dataset re-versioned twice (rawsky2 code, then the variants+pt_tabular fix). **Collect next session:**
  `kaggle_run/collect.py --pull b-lgbm-rawsky2 b-xgb-rawsky2 b-cat-rawsky2 b-xgb-rawsky2coarse b-lgbm-rawsky2fine b-gandalf-rawsky2`
  then `blend()`. **Hard-rule test: keep only if full-data nested-CV clears 0.97000.** Per the headline principle,
  a stronger anchor on a GENUINELY NEW basis (TE'd artifact bins + abs-mag physics) should lift even at high corr.
- **PLANNED REGARDLESS — test the FULL Deotte menu through CV (`rawsky3`), don't pre-judge by the plots.**
  User's explicit point (2026-06-24): "we don't KNOW the other groups aren't important, we just suppose."
  So `rawsky3` is NOT conditional on rawsky2 winning and is NOT limited to the TAKEs — it adds the
  MAYBE/SKIP groups too and lets OOF-CV be the arbiter: calculated cats (spectral_calc/pop_calc from colour,
  crossed + TE'd), quantile-bin crosses (q=64 alpha×delta / colour×colour / z×mag, TE'd), flux + mag-shape
  stats (slope/curvature), AND the colour pairs/crosses we "SKIP"ped for rawsky2 (test whether they help a
  LINEAR/NET member or when crossed+TE'd, even if redundant for GBDTs). The plot verdicts only set the ORDER
  we add them; CV decides what stays. (User's framing: "start lean, then full Deotte" — both halves matter.)

### ⭐⭐⭐ 2026-06-23 — CROSSED 0.97000 CV via pure decorrelation (26-member blend)
**Milestone: blend hit exactly 0.97000** (best 23 + 3 new models), entirely from DECORRELATION — no
feature-eng push, no tuning change.
- The 3 new models from the 3-CPU/1-GPU batch: **cat_rawsky** (0.96666, a different LEARNER — CatBoost
  ordered-TE on the rawsky basis), **xgb_rawskyfine** (0.96837), **xgb_rawskycoarse** (0.968).
- Blend deltas vs the 0.96987 best-23: +cat_rawsky −0.00002 (flat), +xgb_rawskyfine +0.00010,
  +xgb_rawskycoarse −0.00003 (flat). **But all 3 TOGETHER = 0.97000 (+0.00013).**
- **LESSON: individually-flat decorrelated models can be JOINTLY additive.** cat_rawsky and
  xgb_rawskycoarse each do nothing alone, yet the trio crosses 0.97 because together they shift the
  blend's error pattern coherently. So judge a *set* of decorrelated bodies, not just one-at-a-time.
  cat_rawsky (different learner) earns its seat only in combination — reinforces diversity > solo acc.
- **xgb multi-resolution replicates the lgbm win** — but note for XGB the FINER grid also helps the
  SINGLE model (xgb_rawskyfine 0.96837 > xgb_rawsky 0.96801), unlike lgbm where grids were solo-flat.
- xgb_rawsky and lgbm_rawsky_bag both DILUTE the 26-set → excluded. FINAL SUB = 26 members, CV 0.97000.
- **realmlp_rawsky (0.96195) is FLAT (+0.00000) → excluded.** It's the most decorrelated body we added
  (corr 0.990 vs lgbm_rawsky, < the GBDTs' 0.997) BUT too weak AND redundant with the nets already in the
  blend (0.9932 vs realmlp_s42, 0.9945 vs mlp_s42). Same lesson as session-1's "blend saturated on the NN
  side": a net that's decorrelated-from-the-GBDTs but correlated-with-the-existing-NETS adds nothing.
  **⇒ 0.97000 (26 members) is the FINAL best for this batch.** Decorrelation lever now ~exhausted on the
  rawsky basis. NEXT real lever for 0.972: Deotte-style feature-eng breadth (public_refs/DEOTTE_ANALYSIS.md)
  — studied, deferred per user.

### ⭐⭐ 2026-06-23 — grid resolution is a DECORRELATION lever (not a strength one) → blend 0.96981
**The key counter-intuitive result of the session.** From the 3-CPU/1-GPU batch (cat/realmlp still running):
- **Grid-resolution sweep is FLAT *as a single model*.** lgbm on raw_sky at 36×36 (0.96874) / 72×72-fine
  (0.96873) / 18×18-coarse (0.96871) — all within 0.00003. So resolution doesn't change solo accuracy; the
  36×36 grid was already at the sky-cell TE's information ceiling.
- **BUT `lgbm_rawskyfine` LIFTS THE BLEND +0.00017 → 0.96981** (best 21 → 22). Same solo accuracy, but the
  FINER grid makes the model commit DIFFERENT errors than the 36×36 lgbm_rawsky already in the blend ⇒
  genuine error-decorrelation the logreg feeds on. **LESSON: feature granularity is a DECORRELATION lever
  even when it's NOT a strength lever — equal solo acc + different error pattern still helps the blend.**
  This is the cleanest example yet that blend diversity ≠ solo accuracy (the project's core thesis).
- **SEED-BAGGING did NOT help the blend** (contrast single-model): `lgbm_rawsky_bag` (mean seeds 42/1/2) =
  0.96893, the strongest SINGLE OOF (+0.00019 over best seed), but in the blend it's flat (swap +0.00000)
  to slightly diluting (+add −0.00004). Reason: the logreg meta-model already averages the correlated
  seeds; an explicit bag of already-present-in-spirit seeds adds nothing. ⇒ **bag for a stronger SINGLE,
  but it's the DECORRELATED variant (fine grid), not the bag, that moves the BLEND.**
- **CONFIRMED — all 3 sky-cell GRID RESOLUTIONS STACK → NEW BEST 0.96987 (23 members, +0.00024).**
  best 21 (0.96964) + lgbm_rawskyfine (72×72) + lgbm_rawskycoarse (18×18) = **0.96987.** Each resolution
  has identical solo acc (~0.9687) and ~0.998 corr, yet all three contribute because they make slightly
  different errors. **Multi-resolution sky-cell encoding is a FREE diversity source** — same model, same
  basis, just 3 grid sizes. Dropping the 36×36 base loses (-0.00011 vs keeping it); the seed-bag still
  dilutes (+fine+coarse+bag = 0.96986 < 0.96987). FINAL SUB = 23-member, CV **0.96987** — only 0.00013
  from 0.97. NEXT: the same multi-resolution trick on xgb/cat; cat-rawsky + realmlp-rawsky still pending.

### ⭐⭐⭐ 2026-06-23 — ISOLATION CONFIRMED ON BOTH FAMILIES: raw+sky_cell BEATS the full rich eng
**lgbm_rawsky_s42 = 0.96874 — the NEW STRONGEST SINGLE MODEL in the project.** Raw 10 cols + ONLY the
sky-cell TE (no colours, no z-interactions). Both GBDT families now tell the SAME story:

| family | raw only | **raw + sky_cell TE** | raw + sky + ALL colour/z math (rich) |
|--------|----------|------------------------|--------------------------------------|
| LightGBM | 0.96837 | **0.96874 (+0.00037)** ← new #1 single | 0.96822 |
| XGBoost  | 0.96745 | **0.96801 (+0.00056)** | 0.96725 |

- **CLEAN VERDICT (both families):** `raw + sky_cell` > `raw` > `rich`. Adding ONLY the sky-cell
  TARGET-encoding lifts both GBDTs; adding the colour/interaction feature-eng on top of that makes them
  WORSE. The sky-cell TE is the ENTIRE useful engineered signal (target-derived info trees can't get from
  raw inputs); the colour/z math is net-harmful correlated noise. ⇒ **drop all colour/interaction
  feat-eng; `raw_sky` is the lean strong basis going forward.**
- **BLEND: +lgbm_rawsky → 0.96964 (+0.00009), NEW BEST (21 members).** As predicted, because lgbm_rawsky
  (0.96874) is a BETTER anchor than lgbm_raw (0.96837) already in the blend, it lifts even at 0.9981 corr
  (contrast xgb_rawsky, which was flat because it didn't beat its anchor). swap-for-lgbm_raw was only
  +0.00007 (< the +0.00009 add) → keep BOTH lgbm_raw and lgbm_rawsky. +xgb_rawsky on top DILUTES
  (0.96957, weaker+redundant) → excluded. **Final sub = 21 members: 17-strong + lgbm_rich + lgbm_raw +
  xgb_raw + lgbm_rawsky, CV 0.96964.**
- **NEXT (priority-2 — where new signal lives, LAUNCHED):** push the sky-cell TE itself —
  `b-lgbm-rawskyfine` (72×72 grid) / `b-lgbm-rawskycoarse` (18×18) running on Kaggle; smoothing sweep next.
  The TE is the proven lever; squeeze it. (4 anchors now span 4 feature BASES — basis-diversity is the lever.)

### ⭐⭐ 2026-06-23 — ISOLATION EXPERIMENT confirms: the SKY-CELL TE is the signal (xgb side)
**The priority-1 experiment lands (XGB half).** `xgb_rawsky_s42` = raw 10 cols + ONLY the sky-cell
target-encoding (no colours, no z-interactions) → **CV 0.96801**.
- xgb_raw (raw only)               = 0.96745
- **xgb_rawsky (raw + sky_cell TE) = 0.96801  (+0.00056 over raw)**
- xgb_rich (raw + sky + ALL colour/z math) = 0.96725  ← *LOWER than rawsky!*
- **CONFIRMED:** adding ONLY the sky-cell TE beats adding the whole colour/interaction feature-eng.
  The colour/z math isn't just redundant — for XGB it's net *harmful* (rich 0.96725 < rawsky 0.96801).
  The ENTIRE useful "rich" signal is the sky-cell TARGET-encoding (target-derived info trees can't
  reconstruct from raw inputs); everything else is dead weight. ⇒ we can DROP colour/interaction
  feat-eng and keep `raw_sky` as the lean strong basis.
- **Blend impact of xgb_rawsky: FLAT (+0.00002 → 0.96956).** Strong (0.96801) but 0.9982 corr with
  xgb_raw (already in the blend) and it doesn't BEAT the lgbm_raw anchor (0.96837) → neither decorrelated
  nor a better anchor ⇒ no lift (textbook headline rule). Great as an *isolation* result, not a blend add.
- **Action items:** (1) await lgbm_rawsky (b-lgbm-rawsky still running) — lgbm is where raw WON, so
  lgbm_rawsky may be the new #1 single AND a better anchor that DOES lift. (2) Then push the TE further
  via the staged `raw_sky_fine`/`raw_sky_coarse` grid sweep + smoothing (priority-2 — where new signal lives).

### ★★★ 2026-06-23 — raw GBDTs lift the blend to 0.96955; raw features WIN for LightGBM
**Headline:** collected last session's 2 pending jobs and one of them — `lgbm_raw_s42` — is the new
**strongest single model in the project (0.96837)**, and it lifts the blend to a **new best 0.96955**
(20 members). `cat_s42` heavy-retune was a near-no-op (0.96622, was 0.96618).

- **`lgbm_raw_s42` = 0.96837 (NEW #1 single).** LightGBM on the BARE 10 CSV cols + the two cats
  (native in-fold TE) + heavy 150-trial tune. It BEATS lgbm_rich (0.96822) and every other full/rich
  lgbm. ⇒ extends the raw-feature verdict from "raw ≈ engineered" to **"raw WINS for LightGBM"** — our
  colour/interaction feat-eng is not just redundant but very slightly *harmful* for lgbm (more correlated
  noise dims it can split on). (xgb_raw was 0.96745, a touch BELOW xgb_heavy 0.96786 — so for XGB raw
  ties-but-doesn't-win; the raw-wins effect is lgbm-specific so far.)
- **Blend (honest nested-CV, manual list):** base 18 (cat_s42 now heavy) = 0.96932.
  - **+lgbm_raw (19) = 0.96951 (+0.00019)** — a stronger anchor lifts even at ~0.996 corr (headline rule).
  - swap lgbm_rich→lgbm_raw (18) = 0.96928 (−0.00004) ⇒ **lgbm_raw is ADDITIVE, not a replacement.**
  - **+lgbm_raw +xgb_raw (20) = 0.96955 (+0.00022) ⭐ NEW BEST.** Both raw GBDTs together beat either
    alone despite xgb_raw↔lgbm_raw corr 0.9977.
- **RULE REFINED — "same-feature models don't stack" → DIFFERENT feature BASES stack.** Last session,
  xgb_rich+lgbm_rich didn't stack (same `rich` basis ⇒ same errors). But `rich` (TE+interaction features)
  and `raw` (bare cols) are GENUINELY DIFFERENT bases, so lgbm_rich + lgbm_raw DO stack even though both
  are lgbm and ~0.996 corr. The operative variable is the FEATURE BASIS, not the model family or the raw
  correlation number. Keep all three anchors: lgbm_rich + lgbm_raw + xgb_raw.
- **Heavy tuning ≈ no-op for CatBoost** (0.96622 vs 0.96618). Don't spend more heavy-tune compute on cat.
- **FINAL SUB: `subs/submission.csv` = 20-member manual blend, CV 0.96955** (write_best_sub.py updated).
- **Infra:** published all OOF to a SEPARATE Kaggle dataset `stellar-s6e6-oof` (378MB) so the code
  workspace stays lean for kernel attach (enables publishing the blend as a notebook later). Added
  `feature_set="raw_sky"` + `raw_sky_fine`/`raw_sky_coarse` (grid sweep) and launched `b-xgb-rawsky` /
  `b-lgbm-rawsky` — the priority-1 raw+sky_cell-ONLY isolation experiment (still running; collect next).

### ★★★ SESSION SUMMARY — 2026-06-22 — broke the "ceiling" 0.96887 → 0.96935 via STRENGTH
**The headline:** last session declared a "structural" level-1 ceiling at ~0.9688. This session proved it
was NOT structural — just under-fed on features and under-tuned. We pushed the blend to **0.96935** (+0.00048)
**entirely by strengthening the anchor**, not by adding decorrelated bodies. Final submission = 18-member
manual blend (17-strong + lgbm_rich_s42), `subs/submission.csv`, CV **0.96935**.

**What we did (exploration → exploitation phase shift):**
- Added `rich` feature set (sky-cell TE + non-linear z + extra z/colour/mag interactions) and `raw` (10 CSV
  cols only); threaded feature_set through tuning; built `select_topk` (top-K params re-ranked on the FULL
  fold-0 split = "wider sample for final tuning"); recorded tune-budget into OOF sidecars.
- Ran ~13 new models: feature-subset variants, DART, rich (xgb/lgbm), heavy-Optuna (100tr/100k/top5),
  rich+heavy, raw. Killed xgb-DART after 4h (O(rounds²), low-value 0.964).

**Rules learned (the durable deliverable):**
1. **HEADLINE — what lifts a logreg blend:** BOTH levers (decorrelation AND heavy tuning). A model helps if
   **strong+decorrelated** OR **very-strong-even-if-correlated** (meta-model reweights to a better anchor).
2. **Must BEAT the current best anchor** — stronger-than-your-own-prior isn't enough (xgb_heavy 0.96786 > its
   own prior but only tied lgbm_rich's 0.96822 ⇒ flat).
3. **Same-feature models don't stack** (xgb_rich + lgbm_rich = lgbm_rich alone — identical basis, identical errors).
4. **Lever-stacking is MODEL-SPECIFIC:** rich+heavy stacked on xgb (→0.96822) but NOT lgbm (lgbm_richheavy
   0.96781 < both rich-only and heavy-only).
5. **Blend SATURATES ~0.96935** — all rich/heavy anchors converge to ~0.96822 solo, ~0.997 corr ⇒ interchangeable.
6. **greedy_select on a subsample OVER-PROMISES** (0.96978 split-acc → 0.96925 full-CV); confirm on full data.
   Bonus: a lean 7-model blend ≈ the 18-member one ⇒ most members are ballast.
7. **raw ≈ full ⇒ our engineered features are MOSTLY REDUNDANT** (xgb_raw 0.96745 on 10 cols ≈ full-feature).
   The ENTIRE rich gain came from the **sky-cell TARGET-encoding** (target-derived info trees can't reconstruct).

**Compute/infra notes:** 5 CPU concurrent OK (briefly tried 4, reverted); GPU not nets-only (use when faster,
separate pool); DART low-value+slow (cap 300 rounds, prefer GPU/LGBM); always update local_leaderboard.md.

**STILL PENDING at session close (running, no OOF yet):** `b-cat-heavy` (cat heavy-Optuna), `b-lgbm-raw`
(lgbm on raw — will double-test the redundancy finding on a 2nd family). Collect next session via
`kaggle_run/collect.py --pull b-cat-heavy b-lgbm-raw`; neither expected to beat the 0.96822 anchor.

**NEXT SESSION (priority order):**
1. ⭐⭐ **`raw + sky_cell` isolation experiment** (highest info) — add `feature_set="raw_sky"`, confirm the
   sky-cell TE is the WHOLE rich gain; if so, drop colour/interaction feat-eng as dead weight.
2. **Push target-encoding** (where the real new signal lives): grid size, smoothing, per-cell redshift-mean
   + other target-derived aggregations.
3. **Fine-tune more GBDTs** with rich+heavy; collect the 2 pending.
4. **Decorrelated-AND-strong models** (the only thing that can break saturation): SAINT/NODE/GANDALF/DCN nets.
5. Deotte's RealMLP-v5 notebook (deferred — heavy feat-eng) once our own ideas exhausted.
See ROADMAP.md, local_leaderboard.md, and the headline principle at the top of this file.

### ⭐ BREAKTHROUGH: rich features broke the 0.96885 ceiling — STRONGER-but-correlated DOES lift the blend — 2026-06-22
- **xgb_rich_s42** (the `rich` feature set: sky-cell TE + non-linear z + extra z-interactions) solo
  **0.96725** (+0.00056 over plain xgb_s42 0.96669). Correlation to the other strong GBDTs ~**0.997**
  — i.e. STRONG but NOT decorrelated.
- **Honest nested-CV blend: 17-strong 0.96883 → +xgb_rich_s42 = 0.96912 (+0.00029).** First meaningful
  blend move in the project, and it CROSSES the old 0.96885 level-1 ceiling.
- **⚠️ This overturns a prior conclusion.** We had said "every strong model is ~0.99 corr → redundant →
  flat." The CAUSAL claim was wrong. What's poisonous is **weaker-AND-correlated** (subsets, generative
  models). **Stronger-AND-correlated still lifts the blend** because the logreg meta-model shifts weight
  to the better anchor. Proof: xgb_rich is ~0.997 corr yet lifts +0.00029 BECAUSE it's strictly
  stronger; the subset variants (also correlated, but WEAKER) were flat (+0.00004).
- **The lever is now unambiguous: MAKE THE ANCHOR STRONGER, even if correlated.** Exactly the
  exploitation-phase bet. The `rich` feature signal + heavy-Optuna are the two ways to do it, and both
  are validated by this result. (cat_s1 seed-bag +0.00007 alone, slightly DILUTES when added with rich
  → keep rich-alone; weak seed-bags aren't the move.)
- **Next:** run lgbm/cat on `rich` too; collect the heavy-Optuna models (if heavier tuning ALSO
  strengthens the anchor, it stacks with rich). Then rebuild the curated blend around the stronger anchors.

- **rich+heavy STACKS (partially): xgb_richheavy_s42 = 0.96822** (rich 0.96725 + heavy on top → 0.96822,
  now TIED with lgbm_rich as joint-best single). Both levers compound on XGB. lgbm_heavy_s42 = 0.96814
  (heavy on full lgbm ≈ lgbm_rich's 0.96822, so for lgbm rich≈heavy, no big stack there). Awaiting
  lgbm_richheavy — if it stacks like xgb did it could be the first model to clearly BEAT 0.96822.

- **rich+heavy stacks on XGB but NOT lgbm: lgbm_richheavy_s42 = 0.96781** — BELOW both lgbm_rich
  (0.96822, rich-only) and lgbm_heavy (0.96814, heavy-only). For lgbm the two levers don't compound;
  likely lgbm's leaf-wise growth already captures the rich signal, so the extra 100-trial search on the
  rich space just adds tune-split variance. Lesson: lever-stacking is MODEL-SPECIFIC — confirmed on xgb,
  failed on lgbm. No new model beat the 0.96822 joint-best anchor (lgbm_rich / xgb_richheavy) ⇒ saturation
  holds. (Also: the OOF sidecar now records `tune` budget — lgbm_richheavy's sidecar has trials/tune_sample/
  topk, the recording fix works for kernels on the new dataset version.)

- **greedy_select confirms manual blend is best (0.96935 > greedy 0.96925) + repeats the subsample trap.**
  Caruana forward-selection over the 37-pool picked a lean 7-model subset (xgb_richheavy + lgbm_heavy +
  lgbm_dart + histgb×2 + knn×2), split-acc 0.96978 on subsample but only **0.96925 on full-data nested-CV**
  — UNDER the manual 18-member 0.96935. Two lessons: (1) the subsample split-acc over-promises (~+0.0005);
  trust it for RANKING not absolute score / stopping — always confirm on full data (which we did → kept
  the better manual sub). (2) A lean ~7-model blend nearly matches the 18-member one → most of our 18 are
  redundant; the blend's strength comes from ~5-7 genuinely contributing models + the rest are ballast.

- **SATURATION at ~0.96935: the new strong anchors are interchangeable, not additive.** Stack test:
  +xgb_richheavy −0.00006, +lgbm_heavy −0.00001, +both +0.00001 (all noise). Cause: **xgb_richheavy vs
  lgbm_rich corr = 0.9977** — the `rich` feature set makes even DIFFERENT FAMILIES predict near-identically,
  AND xgb_richheavy only TIES lgbm_rich (doesn't beat it), so by the refined rule it can't lift. The blend
  is saturating ~0.96935: all our rich/heavy anchors converge to ~0.96822 solo and ~0.997 corr → one
  anchor is enough, the rest are redundant. To break 0.96935 needs EITHER a model that clearly BEATS 0.96822
  (only lgbm_richheavy might, still running) OR a genuinely DECORRELATED strong model (roadmap: SAINT/NODE/
  GANDALF nets, or a strong raw-feature model). This is the honest level-1 picture: 0.96935, up +0.00048
  from the old 0.96887 — gained entirely by STRENGTHENING the anchor, exactly the exploitation thesis.

- **REFINED RULE (same day): a model lifts the blend only if it's stronger than the CURRENT BEST
  ANCHOR, not merely stronger than its own prior version.** `xgb_heavy_s42` (0.96786, heavy Optuna on
  full feats) is +0.00117 over xgb_s42 AND stronger than xgb_rich — yet adding it to the 0.96935 blend
  did NOTHING (+xgb_heavy -0.00002; swapping it in for xgb_s42 -0.00011). Reason: `lgbm_rich` (0.96822)
  is already the dominant anchor, xgb_heavy is WEAKER than that and ~0.997 corr with the xgb's present.
  So "stronger lifts" means stronger-than-the-best-currently-in, not stronger-than-itself. ⇒ the only
  models that can move 0.96935 now are ones that BEAT lgbm_rich's 0.96822 → that's **rich+heavy**
  (both levers stacked), which is exactly what's running.

- **UPDATE (same day): lgbm_rich confirms + extends it → blend 0.96935.** lgbm_rich_s42 solo 0.96822
  (+0.0007 vs lgbm_s42, TIES our best single on one seed). Blend: 17-strong 0.96883 → +lgbm_rich
  **0.96935 (+0.00052)** — bigger lift than xgb_rich (+0.00029) because it's the stronger model.
  **xgb_rich + lgbm_rich together = 0.96935 = same as lgbm_rich alone:** SAME-FEATURE models DON'T STACK
  (identical feature basis → identical error pattern → the blend keeps the stronger and the other is
  redundant). **Implication for the strategy:** the lever is making the SINGLE anchor stronger (heavy
  tuning, maybe an even richer feature set), NOT adding more rich-feature GBDTs. We're now +0.00048 over
  the old 0.96887 "structural ceiling" — which was never structural, just under-fed on features.

### result: feature-SUBSET variants are flat (decorrelated but too weak) — 2026-06-22
- Collected the first two feature-variant OOFs: **xgb_mags_s42** (mags_only, solo 0.95282) and
  **lgbm_col_s42** (colours, solo 0.94259). Correlation to the pool IS lower than the ~0.99 norm:
  lgbm_col mean-corr **0.9644** (most decorrelated strong-ish model we have), xgb_mags 0.9734.
  Insight: a TRANSFORMED basis (colours) decorrelates more than a SUBSET (raw mags), because colours
  change split geometry while raw mags are a subset trees already use.
- **But the honest nested-CV blend barely moved:** 17-strong baseline **0.96883** → +lgbm_col +0.00000
  → +xgb_mags +0.00002 → +both **0.96887** (+0.00004). Within noise of the ceiling.
- **Lesson (reconfirms the project's core finding):** decorrelation is necessary but NOT sufficient —
  feature-SUBSET models are decorrelated yet too WEAK (they see fewer features) to add signal on an
  already-strong blend. The lever has to be decorrelated AND strong → that's the `rich` (ADD signal)
  and heavy-Optuna kernels, not subsets. Subsets confirmed low-value; don't spend more on them.

### infra: exploitation-phase final tuning — top-K wider-sample re-rank (`select_topk`) — 2026-06-22
- **Phase shift exploration→exploitation** (user's framing): Phase 1 built breadth cheaply (30-trial
  single-split tuning); now we fine-tune for a STRONGER blend. New default = HEAVIER tuning (see
  ROADMAP "STANDING RULE").
- **User point:** "if we tune really heavy we also need a wider sample for final tuning." Reconciled
  the TWO knobs honestly: (1) tune-SAMPLE per trial — LEARNINGS already showed GBDT params are
  scale-invariant so 30k→80k moved CV ~±0.0005 (noise); bumping it mostly cleans the per-trial ranking.
  (2) final FIT already uses full 577k (run_cv never subsamples). The real gap was between them.
- **Built `select_topk()` in trainer.py:** after the cheap 100-trial single-split search, take the
  TOP-K param sets and RE-RANK them on a WIDER split — `score_one_split(sample=None)` = the FULL
  fold-0 split (~460k train rows, vs 50-100k in the search) — then commit the winner to the honest
  5-fold. Catches a param set that wins on the small sample but not at scale (saw exactly this in the
  smoke test: the tiny-sample best was NOT the wider-sample best). Single-split principle preserved:
  the broad sweep is still cheap; only the top-K pay the wider-split cost. New args on xgb/lgbm/cat:
  `--topk K --rerank-sample N` (topk=1 = old behaviour). Per user "Both": heavy kernels now use
  `--tune-sample 100000 --topk 5` (bigger search sample AND wider re-rank).
- **Heavy kernels regenerated** (b-xgb/lgbm/cat-heavy): 100/100/80 trials, tune-sample 100k, topk 5,
  tune-timeout 4500s (headroom for 2× slower trials + the ~5-fit full-split re-rank). Dataset reversioned.

### strategy: STRENGTH push, not just decorrelation — Batch A (decorrelate) + Batch B (strengthen) — 2026-06-22
- **Reframe (user's call):** last session leaned almost entirely on DECORRELATION to break the 0.96885
  ceiling, but our own data proved decorrelation alone is a trap (decorrelated models we have are too
  WEAK; strong ones are ~0.99 correlated). A saturated blend only moves on a model that is BOTH
  stronger than the current best single (~0.9676) AND carries a different error pattern. So this
  session pushes STRENGTH via two underused levers, decorrelation as tiebreaker.
- **Deferred external feature-eng on purpose:** Deotte's exact S6E6 RealMLP notebook
  (https://www.kaggle.com/code/cdeotte/realmlp-v5-for-s6e6) has heavy feature engineering — user wants
  to climb with OUR OWN ideas first before importing his. Noted in memory as deferred reference.
- **Batch A (decorrelation, already-generated kernels, CPU):** pushed r-lgbm-dart, r-xgb-dart,
  r-cat-s1, r-xgb-magsonly, r-lgbm-colours (5 CPU = full concurrency). DART = dropout trees,
  feature-variants = same learner / different feature basis. Awaiting results.
- **Batch B (strength, NEW work):** two arms, generated + staged (push as A frees slots):
  - **B1 heavier Optuna on CURRENT features** — xgb/lgbm 100 trials, cat 80, tune-sample 50k,
    timeout 3000s (vs the old 30 trials). Isolates "does more tuning alone lift the best single?"
  - **B2 NEW features (`rich` set)** — xgb/lgbm on `--features rich`, 60 trials. `rich` = `full` +
    genuinely new EDA-grounded signal: fine **sky-cell target-encoding** (36x36 grid, in-fold,
    leakage-safe via the trainer's TE-then-drop of the `sky_cell` category — QSO swings 0->40%/cell,
    the old 12x12 coarse bins were too blunt), **non-linear redshift** (redshift_sq, log-z x colour),
    **more z x colour** (z_x_iz, z_x_uz) and **z x magnitude** (z_x_r, z_x_i, absolute-mag proxy).
- **Code changes (workspace dataset re-versioned):** added `feature_set='rich'` to data.py; made the
  trainer target-encode+drop ANY extra category column (not just CAT_COLS) so sky_cell flows through
  the leakage-safe fold-wise path and no model sees the raw string; threaded `feature_set` through
  `score_one_split` + the xgb/lgbm `tune()` (was hardcoded 'full' — would've tuned the wrong column
  space). Smoke-tested rich end-to-end locally (5-fold runs, no crash, OOF correctly not saved).
- **What I learned (so far):** the existing `data.py` already had colours/3 z-interactions/coarse sky
  bins — "our feature eng" wasn't greenfield, the new lever is ADDING signal (non-linear z, fine sky
  TE) beyond it. And `score_one_split` silently ignored feature_set — a latent bug that would have
  made any feature-variant TUNED run optimise 'full' params then fit on the variant. Fixed.

### infra: Kaggle kernel launcher + path-discovery fixes — 2026-06-21
- **What:** Built `kaggle_run/launch.py` (generates a kernel folder + `kernel-metadata.json` +
  `entry.py`, pushes it) and `kaggle_run/collect.py` (status + pull OOF). Each kernel attaches the
  competition data + the `stellar-s6e6-workspace` dataset, copies our `src/`+`models/` into
  `/kaggle/working`, and runs `python -m models.<script>`.
- **Bug 1 (code not found):** entry hardcoded `/kaggle/input/stellar-s6e6-workspace/src` →
  `FileNotFoundError`. Kaggle actually mounts datasets at `/kaggle/input/datasets/<user>/<slug>/`.
  **Fix:** entry.py now globs `/kaggle/input/**/src/config.py` to find the code root.
- **Bug 2 (data not found):** `config.py` hardcoded `/kaggle/input/playground-series-s6e6/train.csv`.
  Same nesting issue. **Fix:** `config.py` now DISCOVERS the data dir by globbing
  `/kaggle/input/**/train.csv` and picking the dir that also has test.csv + sample_submission.csv;
  OOF input dirs discovered the same way.
- **What I learned:** never hardcode Kaggle mount paths — they nest unpredictably (`/datasets/`,
  versioned dirs). Always glob under `/kaggle/input`. Also: `datasets create --dir-mode zip|tar`
  both get auto-extracted by Kaggle, so subfolders land as plain files (good). Re-version the
  dataset (`datasets version`) before re-pushing kernels so they pick up code changes.
- **Status:** xgb/lgbm/cat (CPU) + mlp (GPU) pushed v3 with fixes; awaiting results.

### results: first OOFs + first blend — 2026-06-21
- **mlp_s42** (PLR-embedding MLP, GPU T4): CV acc **0.96073**, macro-F1 0.9463.
- **tabm_s42** (batch-ensemble MLP, GPU T4, k=8): CV acc **0.95954**, macro-F1 0.9446.
- **First blend (mlp+tabm)**: CV acc **0.96118** — beats both members (diversity lift confirmed,
  exactly the methodology's premise). Submission written to subs/submission.csv.
- Dominant error is STAR→GALAXY (~7k rows), as the EDA predicted. GBDTs + classical still running.

### FINAL: RealMLP (Deotte #1) is redundant here — ceiling holds at 0.96887 — 2026-06-21
- realmlp_s42 solo = **0.9628** (our BEST single net, > mlp/tabm/ftt). But correlation 0.988-0.994
  with our nets/trees (max 0.9937 vs mlp_s42 — it IS a regularized MLP), so it's another ~0.99 net.
- Blend: 18 strong = 0.96887 → +realmlp (19) = 0.96884 (-0.00004). Flat/slightly negative → NOT added.
- **Conclusion:** even Deotte's top-rated model is redundant with our existing MLPs. Confirms the
  level-1 ceiling = **0.96887** (18-strong blend, C=0.3). Breaking it needs DECORRELATED-and-strong
  base models (ROADMAP Tier 1/4: DART GBDTs, feature-variant models) or — out of current scope —
  level-2 stacking / feature-eng / pseudo-labels. FINAL submission = 18-strong blend 0.96887.

### confirmed: blend regularization (C) is irrelevant — ceiling is structural — 2026-06-21
- C-sweep on the 18-strong blend: C ∈ {0.01..10} → CV 0.96885–0.96887 (0.00002 spread = noise).
- Set blend default C=0.3 (tied-best; mild reg is safer with correlated members). Confirms 0.9688 is
  a STRUCTURAL ceiling, not a tuning artifact — no amount of meta-model regularization breaks it.
  Only new DECORRELATED-and-strong base models could (see ROADMAP).

### CEILING: level-1 blend plateaus at ~0.9688 (short of 0.970) — 2026-06-21
- Definitive blend comparison (honest nested-CV, full data):
  - 24 models (all, incl. weak generative): **0.96875**
  - 18 strong models (drop gnb/qda/lda/sgd/knn_cos/logreg_poly/tabnet_s1/et): **0.96885** ← best
  - earlier 18-strong set: 0.96884
- **Honest conclusion: ~0.9688 is the level-1 logreg-blend ceiling for this feature set.** We are
  +0.0012 short of the 0.970 target. Adding models no longer moves it: every STRONG model is ~0.99
  correlated (redundant), every DECORRELATED model (logreg/knn/generative) is too weak to help on top
  of an already-strong blend. Pruning weak models recovers the dilution but doesn't break the ceiling.
- Per user's mandate (diversity-only, no level-2 stacking), this IS the answer to report. To go higher
  would require what we deliberately excluded: level-2 stacking, feature engineering, or pseudo-labels.
- Process note: full-data nested-CV blend takes ~218s (3.6 min) — earlier `timeout 240-300` runs were
  killing blends mid-fit (false failures). Run blends unbounded in background. Also fixed blend to
  n_jobs=1 + lbfgs (the n_jobs=-1 greedy spawned ~10 procs / loky thrashing — killed by user).
- Greedy selection on a 60k subsample UNDER-selected (3 models, 0.96841): the subsample made the
  per-step accuracy too noisy (~1/60000 granularity) so the >tol stop fired early. Subsample is fine
  for RANKING but not for a precise STOP criterion. Curated subset tests on full data were the fix.

### results: "dump everything" HURT — weak models dilute; greedy selection needed — 2026-06-21
- Added the 6 linear/generative models → 24-model blend = **0.96875, DOWN from 18's 0.96884.**
- **Lesson:** decorrelation is necessary but NOT sufficient — a model must also be strong ENOUGH.
  GNB (0.836), QDA (0.908), LDA (0.911) are decorrelated but too weak; on top of an already-strong
  18-model blend they add more noise than independent signal, and the per-fold logreg can't fully
  zero them out. Naively blending ALL models is the "dump everything" trap.
- **Fix:** added `greedy_select()` to blend.py — forward selection from the best single, adding a
  model only if it improves nested-CV by >tol. Finds the optimal SUBSET instead of dumping all.
  This is standard ensembling practice (Caruana greedy selection). Running over all 27 models.

### in-flight: linear/generative batch shows ideal decorrelated error patterns — 2026-06-21
- linear-s42 saved logreg_poly 0.9490, sgd_log 0.9294, lda 0.9112, qda 0.9085, gnb 0.8361
  (knn_cos still running). Low solo CV but their CONFUSION MATRICES fail very differently from
  trees/nets: GaussianNB massively over-predicts QSO (~34k GALAXY→QSO), QDA over-predicts STAR
  (~26k GALAXY→STAR), LDA spreads errors yet another way. Exactly the decorrelation the blend feeds on.
- **Runtime notes (all compute-bound, NOT hung):** logreg_poly = degree-2 PolynomialFeatures on 577k
  (~350 feats) × 5 folds ≈ 500s/fold. realmlp (GPU T4) = 256 epochs × 5 folds ≈ 46 min/fold ≈ 3.5-4h
  total (fine, <9h limit). pytabkit pip pulls newer numba → harmless dep-conflict warnings vs Kaggle's
  cuML pins (RealMLP doesn't use cuML). GPU confirmed used.

### results: classical batch = biggest blend jump; weakest models helped most — 2026-06-21
- Classical batch (one CPU kernel, 5 models): histgb **0.9676** (ties best GBDTs), rf 0.9594,
  et 0.9563, knn 0.9466, **logreg 0.9317** (worst solo).
- **Blend 0.96815 (11) → 0.96862 (16)** — the biggest jump since the early GBDTs (+0.00047).
- **The proof of the whole methodology:** the correlation matrix shows logreg correlates only
  0.95–0.97 with everything (the one LINEAR model = most decorrelated in the pool), knn 0.976–0.984
  (pure geometry, 2nd most). Despite the WORST solo CVs (0.93, 0.95), they lifted the blend MORE than
  another 0.96 net would — because their errors are independent. Diversity of error pattern > solo
  accuracy. This is exactly why Deotte builds weak-but-different families for the blend.
- Blend (0.96862) now clearly > best single (histgb/xgb_s1/lgbm ~0.9676).

### results: blend climbing as decorrelated GBDTs arrive; tabnet diversity confirmed — 2026-06-21
- Blend: 9 models 0.96774 → +lgbm = **0.96808** (10). xgb_s1 & lgbm_s42 tie as best single (0.9675).
- **tabnet_s42 (0.9560) is the MOST decorrelated model** (0.987 vs others' 0.994+) and lifted the
  blend despite lowest solo CV — the diversity payoff the method predicts.
- **tabnet_s1 with --n-steps 5 → only 0.9409** (vs n_steps=4's 0.9560). TabNet is sensitive to
  n_steps; 5 destabilized it. Lesson: don't over-vary a fragile architecture's structural params when
  seed-bagging — vary the seed, keep the good config. Testing empirically whether 0.941 still helps
  the blend (nested-CV blend tells the truth; exclude if it drops CV).

### perf: tuning was 95% of runtime — single-split objective is ~10× faster — 2026-06-21
- **What:** xgb-s42 took 50 min; the log showed ~48 min was the 25-trial Optuna loop, ~2 min the
  final 5-fold. Each Optuna trial was doing a FULL 5-fold CV on an 80k sample = 5 model fits × 25
  trials = 125 fits just to tune. lgbm ran even longer (>100 min — deep leaf-wise trees).
- **Fix (the key insight):** for TUNING we only need the RELATIVE ranking of param sets, not a
  precise score — a SINGLE train/valid split ranks params ~identically to 5-fold at 1/5 the cost.
  Added `score_one_split()` in trainer.py; the GBDT tune objectives now use it. Also cut defaults to
  15 trials / 30k tune-sample, added a 1200s Optuna timeout, and per-trial logging with flush=True
  (Kaggle batch logs are buffered, so flush makes progress visible). Verified locally: ~10× faster.
- **Why bigger tune-sample barely helps:** good GBDT hyperparameters are largely scale-invariant —
  the param RANKING is stable from 30k to 577k. Tuning on 80k vs 30k moves final CV by ~±0.0005
  (noise for a playground) at 3× the compute. The FINAL fit always uses full 577k (never cut there).
- **Logging gotcha:** Kaggle batch kernels don't stream logs live (buffered); the web UI showed
  "Running for 6093s / Output 0B" with only the first 2 lines. flush=True + per-trial prints fix the
  blindness for future runs. In-flight v3 jobs kept the old slow config (let them finish).

### results: blend SATURATED on the NN side — stop firing nets — 2026-06-21
- Added mlp_s1 (0.9599), tabm_s1 (0.9591), ftt (0.9599) on top of mlp_s42+tabm_s42+xgb. Blend went
  0.96683 (3) → 0.96682 (4) → 0.96686 (5) → 0.96683 (6). **Essentially flat.**
- **What I learned:** the blend is saturated on neural diversity — 5 nets contribute about as much as
  1, because they share an error pattern. Seed-bagging a net gives only a tiny variance gain; a 2nd/3rd
  *architecture* of net gives ~0 once one is present. **Action:** stop spending GPU on more nets; the
  only thing that will move the blend now is decorrelated families — the GBDTs (lgbm/cat, still running)
  and the classical batch (RF/ET/logreg/KNN, very different from both nets and boosting).
- Methodology takeaway for next time: check pairwise OOF correlation BEFORE spending compute on a new
  model — if it correlates >~0.95 with something already in the blend, it won't help.

### results: xgb best single (0.9667); ftt adds nothing (correlation lesson) — 2026-06-21
- **xgb_s42** (tuned, Optuna picked depth=6/lr=0.033): CV acc **0.96669**, macro-F1 0.9550 — new
  best single model. 3-model blend (mlp+tabm+xgb) → **0.96683**.
- **ftt_s42** (FT-Transformer): solo CV 0.95988, but adding it to the blend → 0.96682 (FLAT vs
  0.96683 without it).
- **What I learned (key methodology lesson):** blend lift comes from *uncorrelated* errors, not from
  more models. The three NNs (mlp/tabm/ftt) make highly similar mistakes, so the 3rd net adds ~0.
  The real gains will come from the GBDTs (lgbm/cat), which are genuinely decorrelated from nets.
  Diversity must be diversity of *error pattern*, not just of architecture name. Keep ftt in anyway
  (costs nothing, may help once weights rebalance with GBDTs present).

### infra: re-version dataset before pushing a kernel for a NEW script — 2026-06-21
- **What:** ftt-s42 errored `No module named models.train_ftt` — the script was written after the
  dataset version the kernel attached, so it wasn't in the hub yet.
- **Fix:** always `datasets version` the workspace AFTER adding/editing a script and BEFORE pushing
  the kernel that runs it. Running kernels keep their original snapshot, so this is safe.

### infra: GPU job crashed on P100 — must pin T4 — 2026-06-21
- **What:** mlp-s42 (GPU) errored: `CUDA error: no kernel image is available for execution on the
  device`. Kaggle assigned a **P100 (sm_60)**; its pre-installed PyTorch only supports sm_70+.
- **Fix:** add `"machine_shape": "NvidiaTeslaT4"` to kernel-metadata.json (T4 = sm_75, compatible).
  `enable_gpu: true` alone defaults to P100. The `--accelerator` CLI flag is not reliably honoured —
  use the metadata field. Also added `pick_torch_device()` in trainer.py: tests a tiny CUDA op and
  falls back to CPU if it throws, so a bad GPU degrades gracefully.
- **What I learned:** always pin T4 for torch on Kaggle. Captured in the global /kaggle-cli skill so
  we stop rediscovering it.

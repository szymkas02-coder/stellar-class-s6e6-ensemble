# Local Leaderboard

Top single models by frozen-fold (5×Strat, seed 42) CV **BALANCED accuracy**. Auto-printed by
`python kaggle_run/refresh.py`. Best at top. See [LEARNINGS.md](LEARNINGS.md) for the full log.

> 🛑 **METRIC CORRECTION (2026-06-25): the comp scores BALANCED accuracy, not plain accuracy.** The
> whole table below was built on PLAIN accuracy (the wrong metric) — relabel every number below as
> *plain* acc; it is NOT the competition metric. The model ORDERING mostly survives (balanced vs plain
> rank ±1-4 places; `cat_rawsky2` is #1 on both), but the absolute numbers and "lifts-the-blend"
> verdicts must be re-derived. **Trainers now train with balanced sample_weight; the blender uses
> class_weight='balanced'.** Proven lever: weighting an lgbm lifted balanced acc **+0.010** on one split
> (single line `weight=sample_weight`) — bigger than the entire multi-session plain-acc journey.
> A weighted-retrain wave + a freshly re-derived balanced-acc leaderboard replace this table. The new
> #1 single on BALANCED acc among the OLD (unweighted) OOF is still `cat_rawsky2_s42` (0.95880 bal).

> 📌 **Updated 2026-06-24 (PLAIN-ACC, now superseded)** — FEATURE-ENG push (`rawsky2` = distmod/absmag
> + sky 3D vector + artifact floor-bin TEs) broke the plain-acc ceiling: `lgbm_rawsky2_s42` = 0.96918
> plain, best plain-acc blend 0.97040 (27 members). The 4 rawsky2 GBDTs interchangeable; gandalf flat.
> Prior context: ISOLATION verdict **`raw+sky_cell` > `raw` > `rich`**; LB-top 0.972 = public-LB probing.
> ⭐ HARD RULE: update each session. (Ranks below by PLAIN CV; ★ = in the old 27-member plain-acc blend.)

| rank | model | family | feats | CV acc | macroF1 | note |
|------|-------|--------|-------|--------|---------|------|
| 1 | **lgbm_rawsky2_s42** | lightgbm | **rawsky2** | **0.96918** | 0.9586 | ⭐ NEW #1 — raw_sky + distmod/absmag + sky 3D vec + artifact-bin TEs; lifts blend +0.00029 |
| 2 ★ | **xgb_rawsky2coarse_s42** | xgboost | **rawsky2_coarse** | **0.96917** | 0.9586 | rawsky2 18×18; multi-res VARIANT beats old #1; ALONE gives full blend +0.00040 → 0.97040 |
| 3 | xgb_rawsky2_s42 | xgboost | rawsky2 | 0.96894 | 0.9583 | rawsky2 main; lifts blend +0.00030 |
| 4 | lgbm_rawsky2fine_s42 | lightgbm | rawsky2_fine | 0.96890 | 0.9583 | rawsky2 72×72; lifts blend +0.00034 |
| 5 | lgbm_rawsky_bag | lightgbm | raw_sky | 0.96893 | 0.9582 | 3-seed bag (42/1/2); flat in blend (logreg already avgs seeds) |
| 6 ★ | **lgbm_rawsky_s42** | lightgbm | **raw_sky** | **0.96874** | 0.9579 | raw + ONLY sky-cell TE (36×36); rawsky > raw > rich |
| 3 ★ | lgbm_rawskyfine_s42 | lightgbm | raw_sky_fine | 0.96873 | 0.9580 | 72×72 grid; solo≈base but LIFTS blend (decorrelated errors) |
| 4 ★ | lgbm_rawskycoarse_s42 | lightgbm | raw_sky_coarse | 0.96871 | 0.9579 | 18×18 grid; also stacks |
| 5 | lgbm_rawsky_s1 | lightgbm | raw_sky | 0.96869 | 0.9579 | seed for the bag |
| 6 | lgbm_rawsky_s2 | lightgbm | raw_sky | 0.96854 | 0.9577 | seed for the bag |
| 7 ★ | lgbm_raw_s42 | lightgbm | **raw** | 0.96837 | 0.9575 | 10 raw cols; raw WINS over rich for lgbm |
| 7= ★ | xgb_rawskyfine_s42 | xgboost | raw_sky_fine | 0.96837 | 0.9573 | xgb 72×72; finer grid HELPS single (vs xgb_rawsky); in 26-blend |
| 9 | lgbm_s1 | lightgbm | full | 0.96822 | 0.9572 | full-feature seed-bag |
| 9= ★ | **lgbm_rich_s42** | lightgbm | **rich** | **0.96822** | 0.9573 | STACKS with raw/rawsky (different basis) |
| 9= | xgb_richheavy_s42 | xgboost | rich | 0.96822 | 0.9572 | rich+heavy stacked (0.96725→0.96822) |
| 12 | lgbm_heavy_s42 | lightgbm | full | 0.96814 | 0.9571 | heavy Optuna on full (≈ lgbm_rich) |
| 13 ★ | xgb_rawsky_s42 | xgboost | raw_sky | 0.96801 | 0.9567 | raw + sky-cell TE; confirms sky-TE is the signal |
| 13= ★ | xgb_rawskycoarse_s42 | xgboost | raw_sky_coarse | 0.96800 | 0.9567 | xgb 18×18; flat alone but jointly additive (→0.97) |
| 13 | xgb_heavy_s42 | xgboost | full | 0.96786 | 0.9567 | heavy Optuna on full (+0.0012 vs xgb_s42) |
| 14 | lgbm_richheavy_s42 | lightgbm | rich | 0.96781 | 0.9567 | rich+heavy did NOT stack on lgbm |
| 15 | histgb_s1 | histgb | full | 0.96772 | 0.9566 | |
| 16 | histgb_s42 | histgb | full | 0.96762 | 0.9564 | |
| 17 | xgb_s1 | xgboost | full | 0.96752 | 0.9562 | |
| 17= | lgbm_s42 | lightgbm | full | 0.96752 | 0.9562 | |
| 19 ★ | xgb_raw_s42 | xgboost | **raw** | 0.96745 | 0.9559 | 10 raw cols; eng feats mostly redundant |
| 20 | xgb_rich_s42 | xgboost | rich | 0.96725 | 0.9559 | broke the blend ceiling (06-22) |
| 21 | xgb_s42 | xgboost | full | 0.96669 | 0.9550 | |
| 22 | cat_s42 | catboost | full | 0.96622 | 0.9544 | RE-TUNED heavy — barely moved; heavy tuning ~no-op for CatBoost |
| 22= ★ | cat_rawsky_s42 | catboost | raw_sky | 0.96666 | 0.9548 | DIFFERENT learner (native ordered-TE of sky_cell); flat alone but in the 0.97 trio |
| 23 | lgbm_dart_s42 | lightgbm(DART) | full | 0.96405 | 0.9513 | DART = weakest GBDT; low-value, slow |
| 24 | cat_s1 | catboost | full | 0.96319 | 0.9502 | seed-bag, weaker |
| 25 | realmlp_s42 | realmlp | full | 0.96282 | 0.9494 | Deotte #1; ~0.99 corr → flat in blend |
| 26 ★ | mlp_s42 | mlp_plr | full | 0.96073 | 0.9463 | best net (17-strong core) |
| 27–33 ★ | ftt / mlp_s1 / tabm×3 / rf×2 | nets+trees | full | 0.959–0.960 | ~0.944 | most in 17-strong core |
| 34–35 | et_s1 / et_s42 | extratrees | full | 0.9563 | 0.9399 | |
| 36 ★ | tabnet_s42 | tabnet | full | 0.95598 | 0.9390 | most decorrelated net (in core) |
| 37 | xgb_mags_s42 | xgboost | mags_only | 0.95282 | 0.9354 | feature-SUBSET: decorrelated but too weak |
| 38 | logreg_poly_s42 | logreg_poly | full | 0.94904 | 0.9289 | |
| 39–40 | knn_s42 / knn_cos_s42 | knn | full | 0.946/0.943 | ~0.92 | |
| 41 | lgbm_col_s42 | lightgbm | colours | 0.94259 | 0.9228 | feature-SUBSET: decorrelated but too weak |
| 42 | tabnet_s1 | tabnet | full | 0.94089 | 0.9130 | |
| 43–47 | logreg / sgd / lda / qda / gnb | linear+generative | full | 0.93→0.84 | ↓ | decorrelated but far too weak |

_(47 single-model OOFs + lgbm_rawsky_bag. `kaggle_run/refresh.py` prints the live table; mirror here each session.
The 23-member winning blend = the 17-strong core + 6 anchors marked ★ above; see write_best_sub.py for the exact list.)_

## Optuna / tuning settings per model
What search produced each model (apart from family + feats). `trials` = Optuna trials; `tune-sample` =
rows scored per trial (single-split `score_one_split`, NOT 5-fold); `topk` = top-K params re-ranked on
the full fold-0 split before the final fit (exploitation-phase final tuning, added 2026-06-22).
The default tune-sample is **50000** when not overridden. The FINAL 5-fold fit ALWAYS uses full 577k.

| model | family | trials | tune-sample | topk | notes |
|-------|--------|--------|-------------|------|-------|
| xgb_s42 / xgb_s1 | xgboost | 25 | 50k | 1 | session-1 light tune |
| lgbm_s42 | lightgbm | 25 | 50k | 1 | |
| lgbm_s1 | lightgbm | 30 | 50k | 1 | best full-feature single |
| cat_s42 | catboost | 25 | 50k | 1 | |
| cat_s1 | catboost | 30 | 50k | 1 | |
| xgb_mags_s42 | xgboost(mags_only) | 30 | 50k | 1 | feature-subset variant |
| lgbm_col_s42 | lightgbm(colours) | 30 | 50k | 1 | feature-subset variant |
| lgbm_dart_s42 | lightgbm(DART) | 30 | 50k | 1 | DART, capped 300 rounds |
| xgb_dart_s42 | xgboost(DART) | 30 | 50k | 1 | DART (slow, low-value) |
| **xgb_rich_s42** | xgboost(**rich**) | 60 | 50k | 1 | broke the ceiling |
| **lgbm_rich_s42** | lightgbm(**rich**) | 60 | 50k | 1 | ties #1 single |
| xgb_heavy_s42 | xgboost | 100 | **100k** | **5** | heavy-Optuna (in-flight) |
| lgbm_heavy_s42 | lightgbm | 100 | **100k** | **5** | heavy-Optuna (in-flight) |
| cat (heavy) | catboost | 80 | **100k** | **5** | heavy-Optuna (staged) |
| xgb_richheavy_s42 | xgboost(**rich**) | 100 | **100k** | **5** | rich+heavy stacked (in-flight) |
| lgbm_richheavy_s42 | lightgbm(**rich**) | 100 | **100k** | **5** | rich+heavy stacked (staged) |
| nets (mlp/tabm/ftt/tabnet/realmlp) | — | — | — | — | NOT Optuna-tuned — fixed configs (Tier-2 diversity) |
| classical (rf/et/histgb/knn) | — | — | — | — | NOT Optuna-tuned — sane defaults |
| linear/generative (logreg/lda/qda/gnb/sgd) | — | — | — | — | NOT tuned — fixed |

> ⚠️ The winning **hyperparameters** per model live in each `oof/_<name>.json` sidecar (`params` field).
> This table is the SEARCH budget, not the resulting params. TODO: record trials/tune-sample/topk INTO
> the sidecar `meta` going forward, so this table can be auto-generated like the CV table.

## Blend history
| date | members | CV acc | sub |
|------|---------|--------|-----|
| 2026-06-21 | mlp + tabm (2) | 0.96118 | — |
| 2026-06-21 | + xgb (3) | 0.96683 | — |
| 2026-06-21 | + nets/seeds (6) | 0.96683 | — (saturated on nets) |
| 2026-06-21 | + xgb_s1 + tabnet (9) | 0.96774 | — |
| 2026-06-21 | + lgbm (10) | 0.96808 | — |
| 2026-06-21 | + classical batch (16) | 0.96862 | — (biggest jump) |
| 2026-06-21 | + lgbm_s1 (18) | 0.96884 | — |
| 2026-06-21 | 24 (all, incl. weak generative) | 0.96875 | — (weak diluted) |
| 2026-06-21 | + realmlp (19, Deotte #1) | 0.96884 | — (flat; ~0.99 corr) |
| 2026-06-21 | **18 strong, C=0.3 — prior FINAL** | 0.96887 | subs/submission.csv |
| 2026-06-22 | 17-strong baseline (re-derived) | 0.96883 | — |
| 2026-06-22 | + xgb_mags / lgbm_col (subsets) | 0.96887 | — (flat; decorrelated but weak) |
| 2026-06-22 | **+ xgb_rich_s42 (18)** | **0.96912** | — ⭐ **broke 0.9688 ceiling** |
| 2026-06-22 | + xgb_rich + cat_s1 (19) | 0.96910 | — (cat_s1 slightly diluted) |
| 2026-06-22 | + lgbm_rich_s42 (18) | **0.96935** | **subs/submission.csv** ⭐ **new best (+0.00052)** |
| 2026-06-22 | + xgb_rich + lgbm_rich (19) | 0.96935 | — (same as lgbm_rich alone — same feats don't stack) |
| 2026-06-23 | base 18 re-derived (cat_s42 now heavy) | 0.96932 | — |
| 2026-06-23 | **+ lgbm_raw_s42 (19)** | **0.96951** | — ⭐ raw GBDT lifts (+0.00019 over base18); stronger anchor |
| 2026-06-23 | swap lgbm_rich→lgbm_raw (18) | 0.96928 | — (lgbm_raw is ADDITIVE not a replacement; keep both) |
| 2026-06-23 | + lgbm_raw + xgb_raw (20) | 0.96955 | — |
| 2026-06-23 | + xgb_rawsky (test) | 0.96956 | — (flat; doesn't beat anchor, 0.998 corr w/ xgb_raw) |
| 2026-06-23 | **+ lgbm_rawsky (21)** | **0.96964** | **subs/submission.csv** ⭐ **NEW BEST (+0.00009)** |
| 2026-06-23 | + lgbm_rawsky + xgb_rawsky (22) | 0.96957 | — (xgb_rawsky dilutes; weaker+redundant) |
| 2026-06-23 | swap lgbm_rawsky→bag / +bag | 0.96964 / 0.96959 | — (seed-bag flat/dilutes in blend; logreg already averages seeds) |
| 2026-06-23 | **+ lgbm_rawskyfine (22)** | **0.96981** | — ⭐ finer grid = decorrelation (+0.00017) despite flat solo |
| 2026-06-23 | **+ rawskyfine + rawskycoarse (23)** | **0.96987** | — ⭐ all 3 lgbm grid resolutions stack |
| 2026-06-23 | + cat_rawsky alone (24) | 0.96986 | — (different learner, flat alone) |
| 2026-06-23 | + xgb_rawskyfine alone (24) | 0.96997 | — (+0.00010) |
| 2026-06-23 | **+ cat_rawsky + xgb_rawskyfine + xgb_rawskycoarse (26)** | **0.97000** | **subs/submission.csv** ⭐⭐⭐ **CROSSED 0.97 (+0.00013); jointly additive** |
| 2026-06-23 | + realmlp_rawsky (27) | 0.97000 | — (FLAT; weak net, redundant with existing nets — excluded) |
| 2026-06-24 | + lgbm_rawsky2 (27) | 0.97029 | — ⭐ rawsky2 FE push; stronger anchor on NEW basis lifts +0.00029 |
| 2026-06-24 | + xgb_rawsky2 (27) | 0.97030 | — (+0.00030) |
| 2026-06-24 | **+ xgb_rawsky2coarse (27)** | **0.97040** | **subs/submission.csv** ⭐⭐⭐ **broke 0.97000 via FEATURE-ENG (+0.00040)** |
| 2026-06-24 | + lgbm_rawsky2fine (27) | 0.97034 | — (+0.00034) |
| 2026-06-24 | + all 4 rawsky2 GBDTs (30) | 0.97040 | — (interchangeable — coarse alone already = full gain; rest ballast) |
| 2026-06-24 | + all 5 rawsky2 incl gandalf (31) | 0.97043 | — (gandalf +0.00003 jointly = noise; weak net, not shipped) |

> 🛑 **ALL ROWS ABOVE ARE PLAIN ACCURACY — the WRONG metric. The rows below are BALANCED accuracy (real metric).**

### Blend history — BALANCED accuracy (the real metric, from 2026-06-25)
| date | members | BALANCED CV | public LB | note |
|------|---------|-------------|-----------|------|
| 2026-06-25 | old-27 (re-scored, unweighted OOF) | 0.96777 | — | balanced blender on the old plain-acc member set |
| 2026-06-25 | **+ cat_rawsky2 (28)** | **0.96861** | **0.96944** | ⭐ SHIPPED — `class_weight='balanced'` logreg on UNWEIGHTED OOF |

> 🎯 **METRIC-CORRECTION LB JUMP (2026-06-25): public LB 0.96033 → 0.96944 (+0.0091) from a ONE-LINE blender
> fix** (`class_weight='balanced'`), zero retraining, same OOF. **OOF↔LB gap = −0.0008 (≈0, slightly POSITIVE)**
> — matches Deotte's gap-free profile and confirms the old "0.010 gap" was purely the plain-vs-balanced
> mismatch. CV now predicts LB almost exactly ⇒ CV-selection is trustworthy. The 5 weighted-base retrain
> kernels (w-*) still running should compound further on top of this.

> 📤 **SUBMITTED to LB (2026-06-23) — two-point CV↔LB calibration (PLAIN ACC — now understood as metric mismatch):**
> | submission | CV | public LB | gap |
> |---|---|---|---|
> | 23-member blend | 0.96987 | **0.95962** | 0.01025 |
> | single lgbm_rawsky_bag | 0.96893 | **0.95724** | 0.01169 |
>
> **VERDICT: the blend is NOT overengineered.** It beats the best single by +0.00238 on LB vs only +0.00094
> on CV — the extra members generalize to the hidden test set *better* than CV predicted (a overfit blend
> would have a SHRINKING LB margin, not a growing one). ⇒ the ~0.010 CV↔LB gap is NOT blend overfitting; the
> SINGLE model has an even bigger gap (0.0117). The gap is a **constant offset from train↔test distribution
> difference** (test slightly harder / different public-slice mix), affecting every model uniformly. **So
> CV-selection stays trustworthy** (the hard rule holds — pick by CV). Keep pushing CV; the blend is real lift.

**FINAL SUBMISSION (2026-06-23): `subs/submission.csv` = 26-member manual blend, CV 0.97000 ⭐⭐⭐ CROSSED 0.97.**
= 17-strong core + 9 anchors (lgbm_rich + lgbm_raw + xgb_raw + lgbm_rawsky×{36/72/18} + cat_rawsky +
xgb_rawskyfine + xgb_rawskycoarse). Crossed 0.97 entirely by DECORRELATION (no feat-eng/tuning change). The
3 newest (cat_rawsky different-learner + xgb fine/coarse grids) are each flat ALONE but +0.00013 TOGETHER.
RUNNING: `b-realmlp-rawsky` (GPU, may extend). NEXT real lever for 0.972 = Deotte-style feature breadth
(studied, deferred — see public_refs/DEOTTE_ANALYSIS.md).

## Session 2026-06-23 takeaways
- **⭐⭐⭐ CROSSED 0.97 → blend 0.97000** (26 members) — added cat_rawsky (different LEARNER) + xgb_rawskyfine
  + xgb_rawskycoarse. Each is flat-to-slightly-negative ALONE (cat_rawsky −0.00002, xgb_coarse −0.00003) but
  **+0.00013 TOGETHER**. LESSON: judge a SET of decorrelated bodies jointly, not one-at-a-time — individually
  -flat models can be jointly additive. Reached 0.97 by pure DECORRELATION, zero feat-eng/tuning change.
- **Surveyed the public LB (user q): no hidden modeling trick.** LB-top 0.972 = public-LB PROBING (ridge-flip
  / darkness-voting — overfits the 20% public slice, likely collapses on private). Deotte's strong SINGLES
  (0.967–0.970) = ~370 engineered cols + broad fold-safe TE (sky 3D-vector, distmod abs-mag proxies,
  synthetic-data "artifact" floor-bins, calculated cats). His singles are GENUINELY better models (the 0.010
  CV↔LB gap is real). Feature breadth pays MORE on synthetic data (generator fingerprints). Studied, NOT
  copied — teaching session + borrow-menu in public_refs/DEOTTE_ANALYSIS.md.
- **CV↔LB calibration (2 subs): blend NOT overfit** — beats best single by MORE on LB (+0.00238) than CV
  (+0.00094); the ~0.010 gap is a constant train/test offset (single model has it too) ⇒ keep CV-selection.
- **⭐⭐ best 0.96987** (23 members) — the 3 sky-cell GRID RESOLUTIONS (36×36/72×72/18×18) ALL stack
  (+0.00024) despite identical solo acc (~0.9687) and ~0.998 corr. **Granularity is a free DECORRELATION
  source**: same model+basis, 3 grid sizes → 3 different error patterns the logreg feeds on. Sharpest proof
  yet that blend value ≠ solo accuracy. NEXT: replicate multi-resolution on xgb/cat.
- **Seed-bagging makes a stronger SINGLE but NOT a better blend.** lgbm_rawsky_bag (3 seeds) = 0.96893
  (new #1 single, +0.00019) but flat/diluting in the blend — the logreg already averages correlated seeds.
- **⭐⭐ ISOLATION EXPERIMENT CONFIRMED (both GBDT families): `raw + sky_cell` > `raw` > `rich`.** Adding
  ONLY the sky-cell TARGET-encoding to raw cols lifts both lgbm (0.96837→0.96874) and xgb (0.96745→0.96801);
  adding the colour/interaction feat-eng on top makes them WORSE (lgbm rich 0.96822, xgb rich 0.96725). The
  sky-cell TE is the WHOLE useful engineered signal; colour/z math is net-harmful noise. ⇒ drop it; `raw_sky`
  is the lean strong basis. `lgbm_rawsky_s42`=0.96874 = new #1 single.
- **⭐ NEW BEST blend 0.96964** (21 members) — +lgbm_rawsky lifts it (+0.00009; better anchor than lgbm_raw).
  4 anchors now span 4 FEATURE BASES (rich/raw/rawsky); basis-diversity is the lever. xgb_rawsky DILUTES.
- **⭐ NEW BEST blend 0.96955** (20 members) — driven by `lgbm_raw_s42` (0.96837, then strongest single):
  LightGBM on the bare 10 CSV cols + native-TE'd cats BEATS every engineered-feature lgbm. Extends the
  "raw≈engineered" verdict to "raw WINS for lgbm" — our colour/interaction feat-eng is not just redundant
  but slightly *worse* than nothing for LightGBM.
- **rich & raw STACK (different feature bases) — unlike two rich GBDTs.** +lgbm_raw on the base18 = +0.00019;
  +lgbm_raw +xgb_raw = +0.00022. Swapping lgbm_rich OUT for lgbm_raw LOSES (-0.00004) → lgbm_raw is
  ADDITIVE, keep all three anchors (lgbm_rich + lgbm_raw + xgb_raw). The "same-feature don't stack" rule
  refines to: **different feature BASES stack even at ~0.996 corr, if each is a strong anchor.**
- **Heavy tuning is a near-no-op for CatBoost** (cat_s42 heavy 0.96622 ≈ old 0.96618). Don't spend more
  heavy-tune compute on cat; it was already near its ceiling.
- **Blending procedure CLARIFIED + documented:** we ship a SIMPLE `blend()` on a MANUAL curated list,
  NOT greedy (greedy over-promises ~+0.0005, never wins on full data). See LEARNINGS "BLENDING PROCEDURE".
- **OOF published to a SEPARATE dataset** `stellar-s6e6-oof` (378MB) so the code workspace stays lean for
  kernel attach; enables publishing the blend as a Kaggle notebook later.
- **STILL RUNNING at this write:** `b-cat-rawsky`, `b-realmlp-rawsky` (decorrelation bets — different
  learner/net on the rawsky basis), `b-xgb-rawskyfine`, `b-xgb-rawskycoarse` (replicate the multi-resolution
  decorrelation win on XGB). Collect + blend next.
- **PATH TO TARGET (user, 2026-06-23):** 0.97 is clearly reachable; the LB-top **0.972** is the stretch aim,
  via THREE levers: (1) heavier TUNING of the strong anchors, (2) tuning DECORRELATED members (nets/cat on
  rawsky, multi-resolution on all families), (3) more feature-eng on the TE side (smoothing, per-cell
  redshift-mean aggregations — the proven signal source). Still level-1 blend-only + seed-bagging.

## Session 2026-06-22 takeaways
- **⭐ Broke the 0.9688 level-1 ceiling → 0.96935** (best = 17-strong + `lgbm_rich_s42`, +0.00052). The
  `rich` feature set is the lever: it makes the anchor STRONGER (not just different), and a stronger-but-
  correlated model DOES lift a logreg blend (the meta-model reweights to the better anchor). Confirmed on
  both GBDTs (xgb +0.0006, lgbm +0.0007 solo). `lgbm_rich` (stronger) lifts more (+0.00052) than `xgb_rich`
  (+0.00029); the two together = same as lgbm_rich alone — **same-feature models don't stack**, keep the
  stronger and drop the redundant one. ⇒ next lever is making the single anchor EVEN stronger (heavy tuning),
  not piling on more rich GBDTs.
- **Decorrelation alone is NOT the lever** — feature-SUBSET variants (mags/colours) are decorrelated
  (0.96 corr) but too weak (0.94–0.95) → flat (+0.00004). What's poisonous is weaker-AND-correlated.
- **DART is low-value** (lgbm_dart 0.964, weakest GBDT) AND slow (training ~O(rounds²)); capped to 300
  rounds, won't make the blend.
- **Still cooking:** heavy-Optuna xgb/lgbm/cat (does heavier tuning ALSO strengthen the anchor?),
  rich+heavy combined (b-xgb-rich-heavy), and the rich-pair blend verdict.

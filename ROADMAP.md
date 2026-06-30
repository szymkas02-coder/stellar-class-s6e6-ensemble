# ROADMAP — stronger blend

> 🏁 **SUPERSEDED / HISTORICAL (kept for the learning trail).** This is the 2026-06-23 roadmap, written
> BEFORE the metric correction (it's all PLAIN-accuracy) and before the public-OOF era. **The project is
> DONE: final = LB 0.97088 (Deotte-19 reproduction, balanced-CV 0.97021); the level-1 blend is saturated.**
> For the current state read the CLAUDE.md §7 banner + LEARNINGS.md (newest entries) + the
> `next-session-roadmap` memory. Everything below is the early-exploration record.

> ⭐⭐⭐ **STATUS (2026-06-23): CROSSED 0.97 → blend 0.97000** (26 members). Levers that got us here, all
> DECORRELATION (no feat-eng/tuning change since 06-22): (1) `raw + sky_cell` > `raw` > `rich` — sky-cell TE
> is the whole signal, colour math net-harmful (retired). (2) **Multi-RESOLUTION sky grids** (36/72/18 × {lgbm,
> xgb}) all stack — identical solo acc, different errors. (3) **cat_rawsky** (different LEARNER) — and the key
> nuance: individually-flat decorrelated models can be **JOINTLY additive** (the 3 newest added +0.00013 only
> together). Seed-bagging helps the single, not the blend.
>
> **LB CONTEXT (surveyed 2026-06-23):** LB-top 0.972 is public-LB PROBING (ridge-flip/darkness-voting —
> overfits public slice, not modeling). Our 0.97000 CV → 0.95962 LB is a clean ~0.010-offset model that
> should hold on private. **The ONE legit lever left for 0.972 = Deotte-style FEATURE BREADTH** (~370 cols:
> sky 3D-vector, distmod abs-mag proxies, synthetic "artifact" floor-bins, calculated cats, all fold-safe TE)
> — see public_refs/DEOTTE_ANALYSIS.md. STUDIED, deferred per user (wants to learn it first, not copy).
>
> **NEXT:** collect realmlp-rawsky (may extend). Then decide: feature-eng push (the Deotte menu) vs more
> decorrelated bodies. Untested cheap TE knobs: smoothing, per-cell redshift-mean aggregations.
>
> ⭐ **STATUS (2026-06-22): the 0.96885 "ceiling" was BROKEN → 0.96935.** It was never structural —
> just under-fed on features + under-tuned. The `rich` feature set + heavy Optuna each STRENGTHEN the
> anchor, and a **stronger model lifts the blend even when correlated** (the meta-model reweights to it).
> This overturns the old "strong-but-correlated = flat" rule below: that was only true for models that
> were correlated AND *no stronger*. The real rule: **a STRONGER anchor helps, period; decorrelation is
> a secondary bonus.**

## ⭐ PRIORITIZED ROADMAP (user, 2026-06-22) — order of attack
1. **Fine-tune the models we already have.** Strength is the #1 lever (proven: lgbm_rich alone
   +0.00052; xgb_heavy +0.00117 solo). Heavy Optuna (100 trials/100k/top-5) + the `rich` feature set on
   ALL the GBDTs; re-tune the strong nets if cheap. Squeeze the anchors before adding bodies.
2. **Then test a few decorrelated models from the roadmap table below** (SAINT/NODE/GANDALF/DCN nets,
   DART done) — but only ones that can be reasonably STRONG; decorrelated-and-weak still dilutes.
3. **Feature engineering** — extend `rich` further (it's the proven win); and ⚠️ **DON'T FORGET RAW
   FEATURES** (`feature_set="raw"`, Phase 3 below) — a minimal-basis model is the untried decorrelation
   probe and tells us whether our eng features are signal or noise.

(Old goal 0.970 still the stretch target; we're at 0.96935 and climbing via strength, not breadth.)

> ✅ Original 20-kernel batch (2026-06-21) is GENERATED in `kaggle_run/kernels/r-*`. Most Tier-1/4 are
> now run; the NN-architecture kernels (Tier-2) and seed-bags remain as the "decorrelated models" of
> step 2. Old framing below kept for the model menu, but read it through the corrected rule above.

## How to run (recap — all infra already built)
- Edit/add `models/train_*.py` → `cp` into `kaggle_dataset/` → `datasets version -p kaggle_dataset`
  (bump version) → `python kaggle_run/launch.py --slug <slug> [--gpu] [--pip <pkg>] --cmd "models.X --seed S"`.
- Up to ~5 CPU + ~2 GPU concurrent; each slug unique. GPU jobs MUST keep `machine_shape:NvidiaTeslaT4`.
- Tuning is fast now: single-split objective, 30 trials/50k (`score_one_split`). Blend via
  `python -m src.blend` (or `kaggle_run/refresh.py --corr`). **Check `--corr` before trusting a new model.**
- Blend is heavy (~3.6 min full nested-CV) — run unbounded in background, never with a tight `timeout`.

## Current pool (27 OOFs) — what we already have
GBDTs: xgb(s42,s1), lgbm(s42,s1), cat(s42), histgb(s42,s1) — all ~0.966-0.968, ~0.99 corr.
Trees: rf(s42,s1), et(s42,s1) ~0.956-0.959. Nets: mlp_plr(s42,s1), tabm(s42,s1,s7 wide),
ftt(s42), tabnet(s42,s1) ~0.94-0.96. Simple: knn(s42,cos), logreg(s42,poly), lda, qda, gnb,
sgd ~0.83-0.95. **realmlp_s42 pending** (Deotte #1).

---

## THE 20 — ✅ KERNELS ALREADY GENERATED (just run them)

**All 20 kernel folders exist in `kaggle_run/kernels/r-*` (metadata + entry.py, T4 pinned on GPU,
pip configured). Code is in dataset v11+. To run one:**
```
& "C:\Users\szymo\anaconda3\envs\geo\python.exe" -c "from kaggle.cli import main; main()" \
    kernels push -p kaggle_run/kernels/<slug>
```
Then `kaggle_run/collect.py --pull <slug>` and `refresh.py --corr`. Respect concurrency: ≤5 CPU,
≤2 GPU at once (give running GPU jobs room). **NOTE: re-`datasets version` the workspace only if you
EDIT code; the generated kernels already point at the current dataset.**

| # | slug | what it is | acc / type | run |
|---|------|-----------|-----------|-----|
| **Tier 1 — strong + likely-decorrelated (run FIRST)** ||||
| 1 | `r-realmlp-s1` | RealMLP-TD seed-bag (Deotte #1) | GPU pip | `push -p kaggle_run/kernels/r-realmlp-s1` |
| 2 | `r-realmlp-tds` | RealMLP-TD-**S** preset (diff preprocessing) | GPU pip | … |
| 3 | `r-tabm-big` | TabM k=32 hidden=512 60ep (stronger) | GPU | … |
| 4 | `r-lgbm-dart` | LightGBM **DART** (dropout trees → decorrelated) | CPU | … |
| 5 | `r-xgb-dart` | XGBoost **DART** | CPU | … |
| 6 | `r-cat-s1` | CatBoost seed-bag (most-decorrelated GBDT) | CPU | … |
| **Tier 2 — new NN architectures (real new error surfaces)** ||||
| 7 | `r-gandalf` | GANDALF gated net (pytorch_tabular) | GPU pip | … |
| 8 | `r-tabtransformer` | TabTransformer (cat-token; our cats are strong) | GPU pip | … |
| 9 | `r-node` | NODE differentiable trees (GBDT↔NN bridge) | GPU pip | … |
| 10 | `r-dcn` | DCNv2 cross-network (explicit feature crosses) | GPU pip | … |
| 11 | `r-pttab-ftt` | FT-Transformer (pytorch_tabular impl, seed 7) | GPU pip | … |
| 12 | `r-cnn1d` | 1D-CNN over features (unusual bias) ⚠️ weak in smoke | GPU | … |
| **Tier 3 — tree variety (cheap CPU)** ||||
| 13 | `r-trees-strong` | deep ExtraTrees(1000) + entropy/balanced RF | CPU | … |
| 14 | `r-gbdt-seedbag-s2` | xgb seed 2 | CPU | … |
| 15 | `r-gbdt-seedbag-s3` | lgbm seed 3 | CPU | … |
| 16 | `r-histgb-s2` | histgb seed 2 | CPU | … |
| **Tier 4 — feature-variant models (decorrelation lever; run with Tier 1)** ||||
| 17 | `r-xgb-magsonly` | XGB on **raw mags only** (diff splits) | CPU | … |
| 18 | `r-lgbm-colours` | LGBM on **colours only** | CPU | … |
| 19 | `r-xgb-poly` | XGB on **poly/ratio features** | CPU | … |
| 20 | `r-knn-colours` | KNN + logreg on colours feats | CPU | … |

⚠️ **cnn1d** scored ~random in a 1-epoch/3k smoke — may be weak at scale; keep only if `--corr` shows
it's decorrelated AND the blend improves. The pytorch_tabular archs (7-11) are untested locally (lib
not installed) — watch their first run logs; if an arch's Config name differs by version, the script
falls back to a category-embedding MLP (still usable diversity).

### ⭐ DON'T GIVE UP ON RealMLP — fetch Deotte's original config first
Our `realmlp_s42` (RealMLP_TD defaults) scored 0.9628 solo but was ~0.99 corr → flat in blend. BUT
that may be OUR default config, not RealMLP itself. **Next session, FIRST thing: fetch Deotte's
original Kaggle notebook/writeup for S6E6 and copy his EXACT RealMLP params/preprocessing** — he rated
it his #1 model (CV 0.9544 in his table on a harder metric), so he likely tuned it or used non-default
architecture/embeddings/epochs that make it both stronger AND less correlated than our TD-default run.
- How to find it: `kaggle kernels list --search "stellar realmlp"` / `--search "S6E6 realmlp"`, or
  his discussion post; also try `--user` for known top competitors. Pull with `kernels pull <ref>`.
- Then re-run train_realmlp.py with his params (may need to expose more args: hidden sizes, lr schedule,
  num embeddings, plr, etc. via pytabkit's RealMLP_Classifier custom config rather than the TD preset).
- Re-check correlation: if his config drops below ~0.985 corr, it could finally help the blend.

### Wildcards (NOT generated — add if you want more): SAINT, TabICL/TabPFN-v2 (Deotte used TabICL),
GrowNet, ExcelFormer, ModernNCA, UMAP-embedding KNN. Mostly `--pip`, GPU.

---

## PHASE 3 (added 2026-06-22) — raw-features-only models  ✅ DONE (key result)
**Why:** every existing OOF used `feature_set="full"` (24 ENGINEERED cols) — we NEVER ran on the bare
CSV. A minimal-basis model tests whether the eng features help and is maximally decorrelated.
- `feature_set="raw"` = the 10 original CSV cols only. **RESULT: xgb_raw_s42 = 0.96745** (heavy 150-trial
  tune) — basically MATCHES the full-feature heavy models and BEATS xgb_rich (0.96725), and is still
  ~0.995 corr. ⇒ **our engineered colours/interactions are MOSTLY REDUNDANT** (trees find the same info
  from raw mags+redshift). So raw is strong-but-correlated → doesn't lift the blend, but it's the most
  informative experiment: it proves the eng feats are convenience, not signal.

### ⭐⭐ NEXT-SESSION ISOLATION EXPERIMENT — test ONLY `raw + sky_cell` (HIGH PRIORITY)
**Hypothesis (well-supported):** the ENTIRE `rich` gain (+0.0007) came specifically from the **sky-cell
TARGET-ENCODING** — the one feature derived from the TARGET, which trees CANNOT reconstruct from raw
inputs — NOT from the colour/z-interaction math. raw≈full proves the colour/interaction feats add nothing;
rich>full isolates that the delta is the sky-cell TE.
- **The experiment:** add a `feature_set="raw_sky"` to data.py = the 10 raw CSV cols + ONLY the `sky_cell`
  category (target-encoded in-fold, leakage-safe, same as rich). NOTHING else — no colours, no
  interactions, no log/flag z-cols. Run xgb/lgbm `--features raw_sky --suffix rawsky`, heavy tune.
- **Predicted outcome:** raw_sky ≈ rich (~0.9672–0.9682). If TRUE → CONFIRMED the sky-cell TE is the whole
  story, and we can DROP all the colour/interaction feature-eng as dead weight (simpler, faster, same
  score). If raw_sky < rich → some of the colour/z math DOES matter after all. Either way it cleanly
  attributes the gain. Cheap to run (few features). This is the single highest-information next experiment.
- **Then:** push the sky-cell TE further — finer/coarser grids, different smoothing, maybe TE other
  target-derived aggregations (per-cell redshift mean, etc.) since target-encoding is where the real new
  signal lives.

## ⭐ PROJECT PHASE SHIFT (2026-06-22): exploration → exploitation
Phase 1 (done) was **exploration**: build BREADTH cheaply — many model families, light tuning, find
what works and what's decorrelated. That's why tuning was deliberately cheap (30 trials). **We are now
in Phase 2 — exploitation/fine-tuning**: the families are known, the ceiling is mapped, and the goal is
to make the BLEND STRONGER. That means investing compute to make each base model as strong as it can be
(heavier tuning), squeezing the chosen feature sets, and curating the final blend — not casting a wider
net of cheap models. Read every "Strategy note" below through this lens: default to DEPTH over breadth.

## Strategy notes for next session
- ⭐ **STANDING RULE (added 2026-06-22) — HEAVIER tuning by default in basically all future runs.**
  The ceiling is structural and decorrelated-but-weak models don't break it, so we now need a STRONGER
  base. Default tuning budget goes UP: **~100 trials (xgb/lgbm), ~80 (cat), tune-sample 50k,
  tune-timeout ~3000s** — NOT the old 30 trials. This does NOT revoke the single-split principle: keep
  scoring each trial on ONE split (`score_one_split`) — that's the SPEED trick — but spend the saved
  compute on MORE trials / WIDER search, not on cheaper runs. A stronger best-single lifts the whole
  blend's floor. (Reconciles with CLAUDE.md §4's "30 is the sweet spot": that held while we were
  building BREADTH cheaply; now that breadth is saturated and we need DEPTH/strength, trade compute for
  trials.) Tier-2 diversity models can still stay light — heavy tuning is for the models meant to be
  strong (GBDTs, the rich/raw variants, any model we expect to be a blend anchor).
- **Run Tier 1 + Tier 4 first** — best expected value (decorrelation via DART/different-features is
  the most reliable lever now that vanilla strong models are saturated).
- After each batch: `refresh.py --corr`, keep only models that *improve* the honest nested-CV blend.
- Build a proper **greedy/pruned final blend** but SELECT on subsample for ranking only, then confirm
  the chosen subset on full data (don't trust the subsample's stopping point — it under-selected this
  session). Consider tuning blend `C` (see C-sweep result in LEARNINGS).
- Honest expectation: 0.970 may need level-2 stacking / feature-eng / pseudo-labels (currently OUT of
  scope per user). If diversity-only tops out ~0.969, that's the level-1 answer — report it.
- See [LEARNINGS.md](LEARNINGS.md) for the full why, [CLAUDE.md](CLAUDE.md) for rules,
  [local_leaderboard.md](local_leaderboard.md) for scores.

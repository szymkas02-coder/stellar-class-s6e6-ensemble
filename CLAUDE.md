# CLAUDE.md — Stellar Class (Playground S6E6)

Operating manual for working in this repo. Read this first, every session.

---

## 1. What this project is

A **learning playground**, not a job. The goal is to *learn the Chris-Deotte multi-model
+ OOF-ensemble methodology by actually doing it* — even at small scale — not to win.
"Learn at least something" is the success metric. Optimise for understanding and a clean,
reproducible pipeline over leaderboard position.

**Competition:** Kaggle Playground Series **S6E6 — "Predicting a Stellar Class"**.

| Fact | Value |
|---|---|
| Task | 3-class classification |
| Target | `class` ∈ {GALAXY, QSO, STAR} |
| Metric | **BALANCED accuracy** (mean per-class recall) — *corrected 2026-06-25; see banner below* |
| Train rows | 577,347 |
| Test rows | 247,435 |
| Missing values | none |
| Class balance | ~65% GALAXY / ~20% QSO / ~14% STAR (imbalanced) |

> 🛑 **METRIC CORRECTION (2026-06-25) — we had the metric WRONG for the whole project.** The
> competition page says: *"Submissions are evaluated on **balanced accuracy** between the predicted
> class and observed target."* Balanced accuracy = the **unweighted mean of per-class recall**
> (recall_GALAXY + recall_QSO + recall_STAR)/3 — it weights the rare STAR (14%) and QSO (20%) classes
> EQUALLY to GALAXY (65%). We had optimised **plain** accuracy (fraction of all rows correct), which
> over-rewards the majority class. **Every pre-2026-06-25 CV number, "lifts-the-blend" verdict, and
> tuning target was scored on the wrong metric** and may not hold. What survives: the OOF probability
> matrices, the infra, and the model *ordering* (the two metrics rank our models ~identically — ±1-4
> places). What changed: trainers now train with **balanced sample_weight** + balanced-acc objective,
> the blender uses **class_weight='balanced'** + balanced-acc CV (matching Deotte's `xgb-v5-for-s6e6`,
> who uses `sample_weight='balanced'` + balanced eval_metric, plain argmax, NO threshold tuning).
> When reading old LEARNINGS entries, mentally relabel their "CV acc" as plain accuracy.

> ⚠️ **The Deotte writeup the user shared is a DIFFERENT competition** (May 2026 — binary
> **AUC**, survival/"hazard"/Cox language). Borrow his *method* (many diverse single models →
> OOF → logistic-regression blend), **not** his metric or model menu. Our metric is **balanced
> accuracy**, our problem is **3-class softmax**. When his notes say "AUC" or "logits",
> translate: for us a model's OOF output is a **3-column probability matrix**, and the blender
> is a **multinomial** logistic regression on stacked OOF probs (or their log).

---

## 2. Where things are

```
data/playground-series-s6e6/   train.csv, test.csv, sample_submission.csv (+ .zip)
eda/                           publication-grade EDA (HTML report + executed notebook)
  Stellar_Classification_EDA.html   <- read this for the data story
  build_figures.py / stellar_style.py / make_notebook.py
LEARNINGS.md                   running log: experiments, CV scores, lessons (READ + APPEND)
CLAUDE.md                      this file
```

Not a git repo (yet). If we start committing, init first and branch off main.

### Planned layout (create as we go)
```
src/            shared utilities (data loading, CV, metrics, OOF I/O)
models/         one script per model family: train_<family>.py
oof/            saved OOF predictions:  oof_<modelname>.npy  (+ test_<modelname>.npy)
subs/           submission.csv candidates
local_leaderboard.md   top-N single models by CV accuracy (Deotte's idea)
```

---

## 3. The data — what you must remember

Full story: `eda/Stellar_Classification_EDA.html`. Cheat-sheet:

**Columns:** `alpha`/`delta` (RA/Dec sky coords), `u,g,r,i,z` (SDSS magnitudes — *smaller = brighter*),
`redshift`, `spectral_type` (O/B, A/F, G/K, M), `galaxy_population` (Red_Sequence / Blue_Cloud).

**Non-obvious facts (these drive feature engineering):**
- `redshift` is the **top feature** (MI ≈ 0.52 nats) but **corrupted**: ~1.6% negative
  (physically impossible). **Keep the anomalies**, add a flag `is_negative_z` — don't clip/drop.
- The naive rule "z≈0 ⇒ STAR" **fails** (only ~54% of stars sit below z<0.001). Don't hardcode it.
- **Colour indices** (`u-g`, `g-r`, `r-i`, `i-z`) **beat raw magnitudes**. Adjacent bands are
  collinear (r>0.95) — derive colours, optionally drop some raw mags for linear models.
- **Hubble relation** is real and **class-specific**: GALAXY fainter at higher z; QSO flat/luminous;
  STAR = noise. The `redshift × colour` interaction carries signal — let trees find it, and add a
  couple of explicit interaction features for the linear/NN models.
- **Sky position predicts:** QSO fraction swings 0→40% across sky cells (MI≈0.13 each for alpha/delta).
- **Categoricals are synthetic priors with astronomically *inverted* names.** Don't trust the
  physics of the label: `spectral_type='M'` is 95% GALAXY; `Red_Sequence` is 90% GALAXY. Treat them
  as strong learned priors (target/count encode them), not as physical star types.

**Achievable baseline (from EDA):** 3-fold OOF GBDT ≈ **96% accuracy** / 0.947 macro-F1.
The one real failure mode: ~9% of STAR get mislabelled GALAXY. Watch the confusion matrix, not just the scalar.

---

## 4. The methodology (Deotte, scaled to our compute)

The whole game, in order:

1. **One trusted CV scheme, frozen forever.** 5-fold `StratifiedKFold`, **`random_state=42`**,
   shuffle=True. *Every* model uses the *same* folds so OOF predictions are alignable and the
   blend is honest. This is the single most important rule — never change the fold split.
2. **Many diverse single models.** Each writes out: `oof/oof_<name>.npy` (577347×3) and
   `oof/test_<name>.npy` (247435×3). Diversity beats individual strength for the blend.
3. **Tiered tuning — tune the core, leave the rest at defaults.**
   - **Tier-1 core** (the 3 GBDTs: XGBoost, LightGBM, CatBoost): **Optuna ~30 trials on a 50k
     single-split** (TPE + MedianPruner). 30 is the sweet spot — TPE keeps improving to ~30-40 then
     flattens; past that you're buying 4th-decimal gains. The 50k split (vs 30k) gives a cleaner,
     lower-variance per-trial ranking, so each trial guides TPE better — a cleaner signal matters more
     than raw trial count. Cheap now that trials are single-split (~8 min/job).
   - **Tier-2 diversity** (everything else): **one sane config, no tuning.** A different-but-mediocre
     model still lifts the blend; tuning it wastes compute. This is exactly what Deotte did — he tuned
     the "big 6" and left the other ~30 families at defaults *for diversity*.

   ⭐ **PRINCIPLE — tune on a SINGLE split, validate with full CV.** Each Optuna trial scores params
   on ONE train/valid split (`score_one_split`), NOT a 5-fold. Tuning needs the *relative ranking*
   of param sets, not a precise score — a single split ranks them ~identically to 5-fold at **1/5 the
   cost**. So you keep the SAME number of trials (same search budget, same quality) but each trial is
   5× cheaper ⇒ tuning is ~5× faster for an infinitesimal accuracy difference. The honest 5-fold is
   run ONCE at the end with the winning params to produce the real OOF. Corollary: bigger tune-sample
   barely helps (GBDT params are scale-invariant; the ranking is stable from 30k to 577k) — tune on
   ~30k, do the final fit on full data. This is a general principle, not a stellar-specific hack.
4. **Maintain `local_leaderboard.md`** — top single models by CV accuracy. (Deotte's habit; do it.)
5. **Ensemble = OOF stacking.** Fit a **multinomial logistic regression** on the horizontally-stacked
   OOF probability matrices (predict `class` from all models' OOF). Apply the learned weights to the
   stacked *test* matrices → `submission.csv`. This is a **level-1 blend**, no deep stacking, no
   pseudo-labels — exactly his final-solution recipe, adapted to 3-class.
6. **Trust CV over public LB.** Pick final submission by CV. (His regret was overriding his own CV.)

### How "diverse models" maps to our reality
Don't aim for his 218 models. Aim for **a clean handful that each teach something**, e.g.:
GBDTs (XGB, LGBM, CatBoost), a linear baseline (logreg on colours), a KNN, a small MLP/TabM-style
net, a RandomForest/HistGB. Each new *family* adds more blend value than another tuned GBDT.

---

## 5. Compute — EVERYTHING runs on Kaggle

The laptop is old (GTX 1650 4GB) and the user does **not** want it overwhelmed. **All training
runs on Kaggle.** The laptop only authors scripts, pushes kernels, and pulls results. A quick
local smoke-test of *code logic* on a tiny (~5k row) sample is fine — that's seconds — but no
full-data training locally.

### The hub: one Kaggle Dataset, versioned
A single Kaggle Dataset — slug **`szymonkapiski/stellar-s6e6-workspace`** — is the shared project
hub. It holds `src/` code + every `oof/` file. Kernels attach it as **input** (so they all import
the *same* frozen folds + helpers), and we push a **new version** after each run to accumulate OOF
in one place. This is what lets ~5 parallel kernels share state and collect their OOF centrally.

Flow: author locally → upload code to dataset → kernel reads dataset + competition data → kernel
writes `oof_<name>.npy` + `test_<name>.npy` to its `/kaggle/working` output → pull output → add to
dataset (new version) → blender kernel reads all OOF from the dataset.

### Kaggle CPU kernels — the workhorse (up to ~5 concurrent)
GBDTs, classical ML, **and the blender** run here. **Constraint:** ~5 concurrent kernels, but
**each must differ** — distinct **kernel slug** *and* distinct **seed**, or Kaggle serialises /
overwrites them. So parallelism = "5 kernels = 5 seeds, or 5 different families." Use for
seed-bagging (same model, seeds 42/1/2/3 → average OOF) and for running 5 families at once.

### Kaggle GPU kernel — neural nets only (1 job)
TabM, FT-Transformer, MLP-PLR, TabNet, etc. Enable GPU accelerator on these kernels. 577K rows
need real VRAM — the local 1650 can't hold them, which is the other reason DL goes to Kaggle.

### What we persist (and what we deliberately don't)
We save **OOF + test prediction matrices only** (`oof_<name>.npy`, `test_<name>.npy`, `_<name>.json`
sidecar with params/CV). We do **NOT** pickle the fitted model objects. This is standard Deotte
practice and it's enough because:
- **Submissions need no retraining** — `test_<name>.npy` already holds each model's fold-averaged
  predictions on the competition test set. `blend.py` reads those + OOF, applies the logreg weights,
  writes submission.csv. Re-blending / re-weighting is also pure-matrix, no retraining.
- Each model is trained 5× (once per fold); there is no single "the model" to save, and the
  fold-averaged test preds are exactly what the submission uses.
- The ONLY thing this can't do: predict on **brand-new data** that didn't exist at train time. That's
  the sole case needing retraining / saved models.

⚠️ **This "don't save models" rule is specific to PLAYGROUND comps where the full test.csv is given.**
For **Featured / Code competitions the test set is HIDDEN** — you submit a *notebook* that Kaggle runs
against a private (often larger) test set you never see. There you **MUST persist the fitted models**
(fit each on all 577k, pickle/checkpoint to a Kaggle Dataset) and load+predict inside the submission
notebook — saved test preds are useless because the test data isn't known in advance. S6E6 is a
Playground with a given test set, so saving OOF+test preds is sufficient *here*. Adapt per comp type.

### Kaggle CLI invocation on this machine (the `.exe` is missing — use the Python entrypoint)
```
& "C:\Users\szymo\anaconda3\envs\geo\python.exe" -c "from kaggle.cli import main; main()" <args>
```
Username slug: `szymonkapiski`. Creds in `C:\Users\szymo\.kaggle\`. Same `geo` env python runs the EDA.
Use the `kaggle-cli` skill for dataset create/version + kernel push/status/output commands.

---

## 6. Hard rules (do not violate)

1. **Never change the CV folds.** 5×StratifiedKFold, seed 42, shuffle. Frozen.
2. **Metric is BALANCED accuracy** (mean per-class recall — Kaggle scores `balanced_accuracy_score`).
   Report **balanced-acc CV** as the headline number; train every model with **balanced sample_weight**
   and blend with **class_weight='balanced'**. (Track plain accuracy + macro-F1 + the STAR→GALAXY
   confusion as secondary diagnostics — the minority recall is exactly what the metric rewards.)
3. **Save OOF + test preds for every model**, same row order as train/test, as probability matrices.
   No OOF file ⇒ the model can't enter the blend ⇒ it didn't happen.
4. **Keep data anomalies** (negative redshift); flag, don't clip. The signal hides in the artifacts.
5. **One model family per script**, parameterised by seed, so 5 Kaggle kernels differ only by seed.
   Each kernel needs a **distinct slug** too, or Kaggle serialises them.
6. **All training on Kaggle**, never full-data on the laptop. Code → Kaggle Dataset hub
   (`szymonkapiski/stellar-s6e6-workspace`) → kernels read it → OOF flows back into the dataset.
7. **Append every experiment to `LEARNINGS.md`** — what, CV, what you learned. The log *is* the deliverable.
8. **Pick final sub by CV, not public LB.**
9. **No leakage:** target/count encoding of categoricals must be **fit inside each CV fold** (or
   use CatBoost's ordered encoding). Easy place to fool yourself — don't.

---

## 7. Workflow per session

> 🏆🏆 **PROJECT BEST + LB-CONFIRMED (2026-06-28 PM): LB 0.97088 = the DEOTTE EXACT REPRODUCTION** — his 19
> `STACKING_FILES` members + his recipe (logit/C=0.1/5-seed-bag). **His 0.97101 is reproduced** (gap 0.00013 =
> noise). Regen: `src/reproduce_deotte.py` (member map = `DEOTTE19`); shipped file from `deotte-repro19` kernel.
> Path to here: imported his 5 missing members (incl. **dt_xgb3**, whose prob COLUMNS were GALAXY,STAR,QSO —
> swap cols 1↔2 → 0.9651), then ran his exact 19+recipe. KEY INSIGHT: his 19-set has LOWER CV (0.97021) but
> HIGHER LB than our own 22-set (CV 0.97031 / LB 0.97057) — member-SET composition rides the public CV→LB
> variance; his lean-strong-19 wins the LB. (Earlier bests for context: 22-set 0.97057; 18-set 0.97021; 0.96944.)
>
> 🏁 **FINAL STANDING (2026-06-30, deadline): LB 0.97088 = balanced-CV 0.97021 = the Deotte-19 reproduction.**
> Already submitted (Kaggle sub 54139506) and confirmed as our best public LB. `subs/submission.csv` =
> that file (regen: `src/reproduce_deotte.py`, map `DEOTTE19`). **The project is DONE / saturated.**
> The last-day push (collect `build-on-deotte19` + import the only remaining public OOFs `ravi20076` rv_ml/
> rv_realmlp/**rv_gnn** + 3 blend-search jobs `search-deotte19-plus`/`curated-plus`/`stackall-ravi`) found
> **nothing that beats 0.97021** — rv_gnn was the decorrelation wildcard (corr 0.9414) but too weak solo
> (0.93448) to lift an already-strong 19-blend. So the final sub stays 0.97088 (no re-submit; worse/equal
> files only waste a slot).
> ⚠️ ALL levers now EXHAUSTED: our OWN members (build-on-19 → +0.00002 noise); the STACKER knobs (logit/C/
> 5-seed — FALSIFIED, do NOT swap blend.py to logit); the decorrelated public OOFs (ravi GNN flat). The win
> was always the member-SET composition, not knobs. Realistic ceiling ~0.9709–0.9710 is public-slice-bound.
> IF reopened for learning: only genuinely-NEW STRONG decorrelated families could move it (RealMLP w/
> loss_prior, a STRONGER GNN). All compute on Kaggle; **NO heavy local runs**. Kaggle wall = **12h**.
> See LEARNINGS 2026-06-30 + `next-session-roadmap` memory. Infra: `src/search_blend.py`, `train_xgb --gpu`.

1. Read this file + tail `LEARNINGS.md`. **Metric = BALANCED accuracy** (see §1 banner); report balanced-acc CV.
2. Build/extend `src/` CV + OOF plumbing **before** adding models (so all models share folds).
3. Run experiments (right compute tier), save OOF, update BOTH leaderboards: the balanced board
   (`python kaggle_run/refresh_balanced.py --write`) is the live one; `local_leaderboard.md` is the historical
   plain-acc archive (kept, not deleted).
4. Re-fit the logreg blend (balanced, `class_weight='balanced'`), check balanced CV; write a new `subs/`
   candidate if it improved.
5. Append a `LEARNINGS.md` entry. Update memory if a *durable, non-obvious* fact emerged.

# Predicting a Stellar Class — a Chris-Deotte-style multi-model OOF ensemble

A reproducible, well-documented tabular-ML pipeline for the **Kaggle Playground Series S6E6 —
"Predicting a Stellar Class"** competition (3-class classification: `GALAXY` / `QSO` / `STAR`,
577k train rows, scored on **balanced accuracy**).

This was built as a **learning project** — the goal was to actually *do* the
[Chris Deotte](https://www.kaggle.com/cdeotte) methodology end-to-end (many diverse single models →
out-of-fold predictions → a logistic-regression stack), at small scale, on a frozen CV scheme, with
every experiment logged. Optimised for understanding and a clean, honest pipeline over leaderboard rank.

> **Final standing: public LB `0.97088` · balanced-CV `0.97021`.**
> The level-1 OOF blend is genuinely saturated at this level for the available model pool.

---

## The method in one paragraph

One **frozen** cross-validation scheme (5×`StratifiedKFold`, `random_state=42`, shuffle) is used by
*every* model, so each model's out-of-fold (OOF) predictions are row-aligned and stackable. Each model
writes a `577347×3` OOF probability matrix and a `247435×3` test-prediction matrix. A **multinomial
logistic regression** is then fit on the horizontally-stacked OOF matrices (class-weighted, in
logit/log space) and its learned weights are applied to the stacked test matrices to produce the
submission. Diversity of *error pattern* — not raw single-model strength — is what lifts the blend.

The whole thing is scaled down from Deotte's ~200-model solution to **a clean handful of diverse
families** (XGBoost, LightGBM, CatBoost, HistGB, RandomForest/ExtraTrees, KNN, logistic regression, and
several neural nets: MLP-PLR, TabM, FT-Transformer, RealMLP, TabNet) plus publicly-shared OOFs from other
Kagglers, all combined through the same level-1 stack.

---

## What's interesting here (the lessons, condensed)

The full running log is in **[`LEARNINGS.md`](LEARNINGS.md)** — this is a learning project, so the log
*is* the deliverable. A few highlights:

- **The metric was wrong for half the project.** It was silently optimised as *plain* accuracy before the
  competition's **balanced accuracy** (mean per-class recall) was caught. Re-baselining with balanced
  `sample_weight` + a `class_weight='balanced'` blender was a **+0.009 public-LB jump from essentially one
  line**, and it dissolved an apparent "0.01 CV↔LB gap" that turned out to be a plain-vs-balanced artifact.
- **Tune on a single split, validate with full CV.** Hyper-parameter tuning only needs the *relative
  ranking* of param sets — a single train/valid split ranks them ~identically to a 5-fold at 1/5 the cost.
  Same search quality, ~5× faster. The honest 5-fold is run once at the end with the winning params.
- **The sky-cell target-encoding is the whole feature-engineering gain.** Trees on the 10 raw columns ≈
  trees on 24 engineered colour/interaction features; the only feature the trees *cannot* reconstruct from
  raw inputs is a fold-safe target-encoding of the sky-position cell. Colour math was net-neutral-to-harmful.
- **A member must be decorrelated AND strong-enough — or strictly stronger than the best anchor.** A weak
  but uniquely-decorrelated model (e.g. a GNN at 0.934, correlation ~0.94 to the pool) does **not** lift an
  already-strong blend; neither does a strong-but-redundant twin (~0.99 correlation). This single rule
  explains every flat result in the log.
- **The +0.0009 gap to the top stacker was member-SET composition, not stacker knobs.** A controlled
  ablation falsified the "logit transform / C / seed-bag" hypotheses; reproducing the exact 19-member set
  closed the gap. (A leaner-but-stronger member set can ride the public CV→LB variance more favourably.)

---

## Repository layout

```
src/                core pipeline (importable package)
  config.py           frozen CV constants, paths, class order (Kaggle-path aware)
  data.py             raw data loading + target extraction
  cv.py               the ONE frozen fold split (never change it)
  trainer.py          shared train/eval loop, single-split tuning objective, OOF I/O glue
  oof.py              save/load OOF + test prediction matrices
  blend.py            the multinomial-logreg stack (honest nested-CV evaluator + submission writer)
  deotte_stacker.py   Deotte's stacker recipe (logit / C / seed-bag) + ablation harness
  reproduce_deotte.py faithful reproduction of his 19-member stack (the LB-best result)
  search_blend.py     bounded greedy member-set search over the full OOF pool
  subset_search.py    Caruana forward-selection candidate generator

models/             one script per model family: train_<family>.py
                    (parameterised by --seed; each emits oof_<name>.npy + test_<name>.npy)

kaggle_run/         the Kaggle harness: launch.py (push a kernel), collect.py (pull OOF),
                    fetch_logs.py, the OOF importers (import_*_oof.py), and the
                    experiment/blend test_*.py scripts that drove the LEARNINGS log.
  public_refs/        OUR study notes on others' approaches (DEOTTE_ANALYSIS.md, PUBLIC_OOF_CATALOG.md)

eda/                a publication-grade EDA (standalone HTML report + executed notebook + figure code)
CLAUDE.md           the project operating manual / methodology spec (read first)
LEARNINGS.md        the full experiment log — what was tried, the CV score, and what it taught
local_leaderboard*.md   single-model leaderboards (plain-acc archive + the live balanced-acc board)
```

> **Not included in this repo (by design):** the Kaggle competition `data/` (their ToS — don't
> redistribute), the ~2.7 GB of OOF/test prediction matrices (regenerable; hosted on Kaggle), and the
> downloaded copies of other Kagglers' notebooks (referenced by URL in `public_refs/`, not republished).

---

## Reproduce

All heavy training runs on **Kaggle kernels** (the dev machine is a 4 GB laptop GPU); the laptop authors
scripts, pushes kernels, and pulls results. Locally you can run the CV/blend logic and a tiny smoke test.

```bash
pip install -r requirements.txt
# place the competition CSVs under data/playground-series-s6e6/  (from the Kaggle competition page)

# train one model family (writes oof/oof_<name>.npy + oof/test_<name>.npy)
python -m models.train_xgb --seed 42 --trials 30

# fit the logreg stack on a chosen member list and write a submission
python -m src.reproduce_deotte --write-sub        # the LB-best 19-member reproduction
```

The EDA regenerates from its own scripts — see [`eda/README.md`](eda/README.md).

---

## Credits & honesty notes

- Methodology after **Chris Deotte**'s multi-model OOF-stacking writeups; his
  [GPU logistic-regression stacker](https://www.kaggle.com/code/cdeotte/gpu-logistic-regression-stacker)
  is the same level-1 stack this project implements.
- The blend also includes **publicly-shared OOF predictions** from other Kaggle competitors (Deotte,
  fachri00, lzsecurity, ravi20076) — standard, leakage-safe practice (an OOF for row *i* never saw row
  *i*'s label, whoever produced it). Their *predictions* are used; their notebooks are not republished here.
- Built and documented with the help of Claude Code. **MIT licensed** — see [`LICENSE`](LICENSE).

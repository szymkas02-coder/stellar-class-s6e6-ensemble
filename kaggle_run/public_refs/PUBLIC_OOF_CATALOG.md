# Public OOF / prediction datasets for S6E6 (import these to break the saturated blend)

The cure for our saturated level-1 blend is a **decorrelated-AND-strong** member. We don't have to
train one — other Kagglers PUBLISH their OOF + test predictions as public Kaggle datasets, and
**Deotte's stacker notebook does EXACTLY our method** (multinomial logreg on stacked raw OOF, no
calibration): `https://www.kaggle.com/code/cdeotte/gpu-logistic-regression-stacker`. Blending these
in is standard practice (leakage-safe: an OOF for row i never saw row i's label, whoever made it).

Importer: **`kaggle_run/import_deotte_oof.py`** — `--src <downloaded dir>`, alignment gate =
argmax balanced-acc ≥0.90 vs our y (a misaligned OOF scores ~chance 0.33). Handles 3 file layouts:
id-col (sort+reindex; ⚠️ Deotte OFFSETS test ids by N_TRAIN → ids 577347..824781), no-id (assume
train order), FLATTENED (one col, 3N rows = [G,Q,S,...]). Writes `oof_<prefix>_<name>.npy` +
`test_<prefix>_<name>.npy` + sidecar. Class order is `GALAXY,QSO,STAR` (= ours) across all sources.

---

## ✅ DONE — imported & validated this session (2026-06-25)

### `cdeotte/s6e6-oof-and-test-preds` — Chris Deotte's 6 models  →  prefix `dt_`
| member | BAL-acc | note |
|---|---|---|
| dt_realmlp2 | **0.96826** | +0.0023 vs our best single (cat_rawsky2w 0.96599) |
| dt_realmlp0 | 0.96817 | +0.0022 |
| dt_lgbm5    | 0.96816 | +0.0022 |
| dt_tabm0    | 0.96518 | flattened layout; −0.0008 |
| dt_tabm1    | 0.96101 | his less-balanced (high plain-acc) |
| dt_xgb6     | 0.96094 | his less-balanced |

His top-3 each STRONGER than anything we've trained, from a different ~370-col balanced-TE pipeline
→ corr to ours ~0.985–0.992 (realmlps most decorrelated). **Decisive blend test set up but NOT yet
run: `kaggle_run/test_deotte_blend.py` (RUN FIRST next session).**

---

## ✅ DONE — imported & validated 2026-06-26 (this session)

### `fachri00/ps6e6-stacker` (520MB) — 43 diverse OOFs  →  prefix `fa_`  (THE RICHEST source)
Importer: **`kaggle_run/import_fachri_oof.py`** (two-dir layout: `oof/<name>_oof.csv` +
`test_pred/<name>_test.csv`, cols GALAXY,QSO,STAR, no id col = train/test order). ALL 43 passed the
≥0.90 alignment gate. **Many are STRONGER than our best own single (0.96599):**
| top fachri members | BAL-acc |
|---|---|
| fa_realmlp5 | **0.96904** |
| fa_xgb3 | 0.96892 |
| fa_yekenot_realmlp | 0.96891 |
| fa_realmlp1 | 0.96881 |
| fa_local_realmlp214_richfe | 0.96833 |
| fa_omid_flaml | 0.96832 |
…down to fa_local_exp63_cuml_rf_sky_depth22 0.95047. Highly diverse families: cat (skybins,
knn-density, spectral-spatial, one-vs-rest), lgbm, realmlp (×5 variants), ft-transformer-lite, cuml RF,
FLAML, tabicl, logreg, nn1/nn2, laksamada/stephen/omid/yekenot contributors.
⚠️ **OVERLAP with Deotte:** `fa_realmlp2_v10 / fa_realmlp0_v12 / fa_lgbm5_v1 / fa_xgb6_v1 / fa_tabm1_v1`
are the SAME models as `dt_realmlp2 / dt_realmlp0 / dt_lgbm5 / dt_xgb6 / dt_tabm1` (fachri re-bundled
Deotte's). Don't double-count — prefer one copy in the final blend.

### `lzsecurity/s6e6-high-scoring-base-model-oof-predictions` — 3 .npy  →  prefix `lz_`
Importer: **`kaggle_run/import_npy_oof.py`** (already (N,3) .npy). ⚠️ Their OOF is AUGMENTED-train
(731273 rows = our 577347 + 153926 original-SDSS rows appended AFTER); the comp rows sit FIRST in
order → the importer slices HEAD N_TRAIN and the gate confirms it (tail scores chance 0.333).
| member | BAL-acc |
|---|---|
| lz_lgb_midnight | 0.96537 |
| lz_xgb_midnight | 0.96483 |
| lz_cat_midnight | 0.96188 |

**Pool after this session: 130 OOFs** (84 ours + 6 dt_ + 3 lz_ + 43 fa_; minus the 5 fa↔dt dups for blending).

---

## ✅ DONE — imported & validated 2026-06-30 (last day)

### `ravi20076/playgrounds6e6publicmodelsv1` — 3 OOFs (incl. a GNN!)  →  prefix `rv_`
The ONLY remaining public dataset with real OOF (train-row) preds, not just test submissions. Layout:
`OOF_Preds_MLV1_1.parquet` / `OOF_Preds_REALMLPV1_1.parquet` (cols p_GALAXY,p_QSO,p_STAR, scaled — argmax
still valid), `oof_GNNV1_1.npy` (577347×3 raw probs). Matching test files: `Mdl_Preds_*.parquet` /
`pred_GNNV1_1.npy`. Staged parquet→npy + renamed pred→test, then `import_npy_oof.py --prefix rv_`.
| member | bal-acc | corr to Deotte-19 mean |
|---|---|---|
| rv_ml | 0.96655 | 0.9938 |
| rv_realmlp | 0.96533 | 0.9954 |
| **rv_gnn** | 0.93448 | **0.9414** ← most decorrelated member in the WHOLE pool; a GNN family we had none of |
`rv_gnn` was the wildcard for the saturated blend (weak solo, but uniquely decorrelated). **RESULT (the 3
`search-*` jobs, `src/search_blend.py`): all 3 ravi members HURT or were flat** in the Deotte-19 blend
(base19 0.97021 > base19+gnn 0.97018 > base19+ravi3 0.97009). rv_gnn is too WEAK solo (0.93448) to add
signal on top of an already-strong 19-blend — decorrelated-but-not-strong-enough. NOT shipped; final stays
LB 0.97088. See LEARNINGS 2026-06-30.

**❌ The other last-day candidates are TEST SUBMISSIONS only (not OOF) — can't stack:** `raunakdey07/...`
(files `submission 0.972xx.csv`), `fachri00/s6e6-submission` + `safar1/ps6e6-dataset(s)` (files named
`0.96xxx.csv`, same set), `mehrankazeminia/s6e6-97181` (single submission.csv).

---

## ⏳ TODO — import next (priority order)

### Per-contributor datasets named in Deotte's stacker notebook (follow its links for exact slugs)
yekenot RealMLP v12, donmarch14 TabM v2 / XGB v1 / Cat v2, nawfeelrahman RealMLP v10,
mikhailnaumov XGB v2, omid LGBM v1, kirill0212 (Cstdy) XGB v1 / TabM v1 (one-vs-rest models).
Deotte's "Version 9" consolidates many of these into one dataset — find that slug = fastest path.

---

## ❌ SKIP — not OOFs (submission CSVs only, can't fit stack weights)
- `nina2025/ps-s6e6` — files named by LB score (`0.96918.csv`, …) are 247k-row TEST submissions
  (single `class` col), NOT OOF. No OOF ⇒ can't enter the logreg stack. (Could only be used as
  hard-vote inputs, low value.) Same likely for `*-final-submission` datasets
  (zoli800/0.97209, vladislavagamova/0.97186, mehrankazeminia/s6e6-97181).

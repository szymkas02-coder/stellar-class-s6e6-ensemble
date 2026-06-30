# Stellar Classification — Exploratory Data Analysis

A publication-grade EDA of the **Kaggle Playground Series S6E6 — "Predicting Stellar
Class"** dataset (577,347 labelled sky objects: galaxies, quasars, stars). Figures are
prepared to journal / assessment-report visual standard.

## Deliverables

| File | What it is |
|------|------------|
| **`Stellar_Classification_EDA.html`** | **Start here.** Standalone, reader-facing report (narrative + figures, no code). Open in any browser. |
| `Stellar_Classification_EDA.ipynb` | The executed notebook (all 8 figures embedded inline) — code + narrative. |
| `figures/*.png` | The nine figures as individual high-resolution PNGs. |
| `stellar_style.py` | The hand-built design system (palette, ramps, rcParams, figure furniture). |
| `build_figures.py` | All figure-generation logic; run it to regenerate every PNG. |
| `make_notebook.py` | Assembles the notebook from markdown + code cells. |

## Headline findings

1. **Galaxy-dominated, imbalanced** — 65 % GALAXY / 20 % QSO / 14 % STAR.
2. **Redshift is the strongest feature but deliberately corrupted** — 1.6 % negative
   (impossible) values; the "z ≈ 0 ⇒ star" rule fails.
3. **Colours beat brightnesses** — `g−r` outranks every raw band; photometry is highly
   collinear (adjacent bands *r* > 0.95).
4. **Real cosmology is recovered** — the Hubble relation for galaxies, standard-candle
   flatness for quasars, noise for stars.
5. **Sky position predicts** — the quasar fraction swings 0 → 40 % across the sky.
6. **The categorical tags defy astrophysics** — "M-type" objects are 95 % galaxies; the
   labels are synthetic priors, not observations.
7. **~96 % accuracy is reachable out of fold** — a fast GBDT baseline already nails it; all
   residual error concentrates on the star→galaxy boundary (~9 % of stars).

## Reproduce

```bash
# from this eda/ directory, using the `geo` conda env's python
python build_figures.py          # regenerates figures/*.png
python make_notebook.py          # rebuilds the .ipynb
python -m nbconvert --to notebook --execute --inplace Stellar_Classification_EDA.ipynb
python -m nbconvert --to html --no-input --embed-images Stellar_Classification_EDA.ipynb
```

Requires: numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, umap-learn, nbconvert.
Input data expected at `../data/playground-series-s6e6/train.csv`.

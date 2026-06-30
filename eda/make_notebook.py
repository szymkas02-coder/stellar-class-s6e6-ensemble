"""
make_notebook.py
================
Assembles the publication-grade EDA notebook (Stellar_Classification_EDA.ipynb)
from a sequence of markdown + code cells. The code cells reuse the validated
plotting functions in build_figures.py so the notebook renders identical figures
inline. Run, then execute with nbconvert.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))

def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ===========================================================================
md(r"""
<div style="background:linear-gradient(110deg,#0B132B 0%,#1C3A5E 55%,#3C6E9C 100%);
            color:#FBFAF7;padding:38px 44px;border-radius:6px;">
<div style="font-size:13px;letter-spacing:4px;color:#5BB8C4;font-weight:700;">
KAGGLE PLAYGROUND SERIES · SEASON 6, EPISODE 6
</div>
<div style="font-size:40px;font-weight:800;line-height:1.08;margin-top:8px;">
Predicting Stellar Class
</div>
<div style="font-size:19px;font-weight:400;color:#cdd7e4;margin-top:10px;max-width:760px;">
An exploratory assessment of 577,347 catalogued sky objects — galaxies,
quasars and stars — and the photometric, spectroscopic and spatial signals
that distinguish them.
</div>
<div style="font-size:13px;color:#8fa3bd;margin-top:22px;">
Exploratory Data Analysis &nbsp;·&nbsp; figures prepared to journal / assessment-report standard
</div>
</div>
""")

# --------------------------------------------------------------------------- #
md(r"""
## Executive summary

> *Read this page alone and you will know what the data says.* The remainder of the
> report is the evidence behind each statement, one figure at a time.

This dataset asks us to classify every object in a wide-field sky survey into one of
three astrophysical categories — **GALAXY**, **quasar (QSO)** or **STAR** — from a
compact set of measurements: five photometric brightnesses (the `u, g, r, i, z`
bands), a `redshift`, the object's position on the sky (`alpha`, `delta`), and two
engineered categorical tags. Six findings frame any modelling effort that follows.

| # | Finding | Why it matters |
|---|---------|----------------|
| **1** | **The sample is galaxy-dominated** — 65 % galaxies, 20 % quasars, 14 % stars. | Class imbalance must be handled; raw accuracy is a misleading score. |
| **2** | **Redshift is the single most informative feature** (mutual information ≈ 0.52 nats) — but it has been *deliberately corrupted*. | It will anchor any model, yet 1.6 % of values are *negative* (physically impossible) and the textbook "zero redshift ⇒ star" rule **fails** here. |
| **3** | **Colours beat brightnesses.** Differences between adjacent bands (e.g. `g−r`) separate the classes far better than any single magnitude. | Feature engineering on colour indices is high-leverage; the raw photometry is highly redundant (adjacent bands correlate *r* > 0.95). |
| **4** | **The data re-creates real cosmology.** Brightness-versus-redshift reproduces the Hubble relation for galaxies, standard-candle flatness for quasars, and pure noise for stars. | Three classes carry three *distinct* physical signatures — a gift for a model that can see interactions. |
| **5** | **Position on the sky is a genuine predictor.** The quasar fraction swings from near-zero to over 40 % between regions of sky. | `alpha`/`delta` are not nuisance columns — they encode survey structure worth ~0.13 nats each. |
| **6** | **The categorical tags defy astrophysics.** "M-type" objects (true red dwarf *stars*) are 95 % galaxies here; the labels are synthetic priors, not observations. | Use them as strong features, but do not trust their astronomical names. |

**Bottom line for modelling.** A gradient-boosted tree on `redshift` + colour indices +
the two categoricals + sky position is strong out of the box — **~96 % accuracy out of
fold** (§10). The marginal gains live in interaction terms (redshift × colour), in robustly
handling the corrupted / out-of-range values rather than discarding them, and above all in
the **star–galaxy boundary**, where essentially all of the residual error concentrates.
""")

# --------------------------------------------------------------------------- #
md(r"""
---
## 1 · Setup & design system

All figures share a single hand-built design system (`stellar_style.py`): a restrained
off-white canvas, a three-hue colour-blind-aware class palette, perceptually smooth
sequential/diverging ramps, and IPCC-style figure furniture (tracked-out kickers, bold
titles, grey sub-titles, faint source notes). Nothing here uses a default Matplotlib style.
""")

code(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns
from scipy import stats

import stellar_style as ss
from stellar_style import CLASS_COLORS, CLASS_ORDER, INK, SUBINK, FAINT, ACCENT, CANVAS
ss.apply_style()

# Reuse the validated, version-controlled figure functions
import build_figures as BF
df = BF.df                     # train set with colour indices already engineered
BANDS, COLORS = BF.BANDS, BF.COLORS
print(f"Loaded {len(df):,} objects · {df['class'].nunique()} classes · "
      f"{df.isna().sum().sum()} missing values")
df.head(3)
""")

# --------------------------------------------------------------------------- #
md(r"""
### 1.1 · Data dictionary

| Column | Type | Meaning |
|--------|------|---------|
| `alpha`, `delta` | float | Right ascension & declination — the object's coordinates on the sky (degrees). |
| `u, g, r, i, z` | float | Apparent brightness in five photometric filters, ultraviolet → infrared. *Larger = fainter* (astronomical magnitudes). |
| `redshift` | float | Spectroscopic redshift — a proxy for distance / recession velocity. |
| `spectral_type` | cat (4) | Engineered tag: `O/B`, `A/F`, `G/K`, `M` (nominally hot→cool). |
| `galaxy_population` | cat (2) | Engineered tag: `Red_Sequence` / `Blue_Cloud`. |
| `class` | target | `GALAXY`, `QSO`, or `STAR`. |

A note on units that recurs throughout: **photometric magnitudes are inverted** — a
*smaller* number is a *brighter* object. Brightness axes in this report are flipped so
that "up" always means "brighter", matching physical intuition.
""")

code(r"""
summary = df[BANDS + ['redshift','alpha','delta']].describe().T[['mean','std','min','50%','max']]
summary.round(3)
""")

# --------------------------------------------------------------------------- #
md(r"""
---
## 2 · The sample

We begin with the shape of the problem. The training set is large (577k objects) and
clean (no missing values), but it is **strongly imbalanced**: galaxies outnumber stars
by more than four to one. Any evaluation must therefore use balanced or per-class
metrics — the competition itself scores on accuracy, so the rare classes (especially
stars) are where models are won or lost.
""")

code("BF.fig1(); from IPython.display import Image; Image('figures/fig1_composition.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 3 · Redshift — the strongest, and most sabotaged, signal

Redshift is, by mutual information, the most predictive single column. In real
astronomy it is almost a give-away: stars sit at *z* ≈ 0, galaxies spread to *z* ≈ 1,
and quasars reach to the early universe at *z* > 2. The ridgelines in panel (a) recover
exactly this ordering.

**But the physics has been deliberately degraded** — and recognising this is the first
non-obvious insight of the analysis:

- **1.6 % of redshifts are negative** (panel b) — a physical impossibility. They are
  concentrated in the STAR and GALAXY classes and are a fingerprint of injected synthetic
  noise. They should be *kept* (they carry class information) but never interpreted
  literally.
- **The textbook "z ≈ 0 ⇒ star" rule breaks** (panel c). Even among objects with
  redshift below 0.001, barely half are stars; quasars and galaxies leak all the way down
  to zero. A naïve threshold rule would misfire badly.
""")

code("BF.fig2(); Image('figures/fig2_redshift.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 4 · Colour — the photometric physics

Astronomers rarely classify on raw brightness; they classify on **colour** — the
*difference* between two bands — because colour is distance-independent and traces an
object's intrinsic spectrum. The data agrees emphatically: the colour index `g−r` alone
carries more class information than *any* of the five raw magnitudes.

Panel (a) is the classic **colour–colour diagram**. The three class clouds occupy
distinct, if overlapping, territory, with the median (✕) of each well separated.
Panels (b–e) show that the separation is broadest in the bluer colours (`u−g`, `g−r`)
and narrows toward the infrared — consistent with the bluer bands carrying the most
discriminating spectral features.
""")

code("BF.fig3(); Image('figures/fig3_colour.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 5 · Cosmology recovered — three classes, three distance signatures

This is the most striking confirmation that the dataset, however synthetic its labels,
encodes **real astrophysics**. Binning apparent brightness against redshift for each
class separately reveals three completely different behaviours:

- **GALAXY** — a clean downward sweep: more distant (higher-*z*) galaxies appear fainter.
  This is the **Hubble relation**, reconstructed from the data alone.
- **QSO** — nearly flat and persistently luminous across an enormous span of redshift.
  Quasars are among the brightest objects in the universe; they behave almost like
  *standard candles* on this plot.
- **STAR** — a structureless blob. Stars are local; their (corrupted) redshift carries
  no distance information, so the relation collapses.

For a classifier, this means **redshift and brightness are far more powerful *together*
than apart** — their interaction is class-specific.
""")

code("BF.fig4(); Image('figures/fig4_hubble.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 6 · Sky cartography — *where* you look matters

It is tempting to treat the sky coordinates as nuisance columns. They are not. Panel (a)
maps object density across the sky and recovers the **survey footprint** — the
characteristic contiguous region a ground-based survey actually observed, ringed by
sparser edges.

Panel (b) is the surprise: the **quasar fraction is strongly non-uniform**, swinging from
near-zero in some sky cells to over 40 % in others against a global rate of 20 %. Part of
this traces real large-scale structure and part traces how the survey targeted different
regions — either way, `alpha` and `delta` are legitimate, non-obvious predictors, each
worth roughly 0.13 nats of mutual information.
""")

code("BF.fig5(); Image('figures/fig5_sky.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 7 · What each feature actually knows

Pulling the threads together, panel (a) ranks every feature by **mutual information** with
the class label — a model-agnostic measure that captures non-linear relationships a simple
correlation would miss. Redshift leads, the colour indices and the two engineered
categoricals form a strong middle tier, and even the sky coordinates clear the raw
infrared bands.

Panel (b) explains *why* the raw bands rank low: the photometry is **extremely redundant**.
Adjacent bands correlate above 0.95 — they largely repeat one another, so once their
*colours* are extracted the raw magnitudes add little. This is the quantitative argument
for engineering colour features rather than feeding in five collinear magnitudes.
""")

code("_ = BF.fig6(); Image('figures/fig6_information.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 8 · The manifold — classes live in distinct neighbourhoods

A final unsupervised check. Projecting the four colour indices plus redshift into two
dimensions with **UMAP** — with no knowledge of the labels — produces a map on which the
three classes settle into largely separate neighbourhoods (panel a). Colouring the *same*
map by redshift (panel b) shows that the dominant axis of the embedding *is* the redshift
gradient: the quasar peninsula is exactly the high-redshift region.

The practical message: the classes are well separated in feature space, so a capable model
should reach high accuracy — the difficulty lies in the overlap zones and the rare-class
boundaries, not in the bulk.
""")

code("BF.fig7(); Image('figures/fig7_embedding.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 9 · The synthetic fingerprint — categories that defy astronomy

The two engineered categorical columns are powerful predictors, but they come with a
warning that is itself an insight. Panel (a): objects tagged `M` — which in real astronomy
denotes the coolest, reddest *dwarf stars* — are here **95 % galaxies**. The spectral-type
labelling is astronomically *inverted*. Panel (b): the `Red_Sequence` tag is an almost
pure galaxy indicator (90 %).

These columns are not observations; they are **synthetic class priors** wearing
astronomical names. Use them as strong features — but never reason about them as if the
names meant what they do in the literature.
""")

code("BF.fig8(); Image('figures/fig8_categoricals.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 10 · The achievable baseline — and where it still struggles

Description is only half of an assessment; a decision-maker also wants to know *what is
achievable* and *where the residual risk lies*. We therefore close the analysis with an
honest, out-of-fold baseline: a fast gradient-boosted classifier on the engineered features,
scored by 3-fold cross-validation so the numbers are not optimistic in-sample estimates.

Two results matter. First, **~96 % accuracy is reachable almost immediately** — the classes
are genuinely separable, as the manifold in Figure 8 anticipated. Second, and more usefully,
the confusion matrix localises *all* of the residual difficulty to a single cell: **roughly
9 % of stars are misclassified as galaxies**, exactly the low-redshift overlap zone the
earlier figures predicted. Quasars and galaxies are almost never confused with each other.

The actionable consequence: future modelling effort should be spent on the **star–galaxy
boundary** (and on the rare-class metrics that expose it), not on squeezing the already-clean
galaxy and quasar predictions.
""")

code("_ = BF.fig9(); Image('figures/fig9_baseline.png')")

# --------------------------------------------------------------------------- #
md(r"""
---
## 11 · Synthesis & modelling recommendations

**What the data is.** A clean, large, three-class sky-survey catalogue whose underlying
physics is real but whose features have been selectively *noised* and whose categorical
tags have been *synthetically relabelled*. It rewards a modeller who reads the physics and
respects the corruption.

**A recommended modelling path, in priority order:**

1. **Engineer colour indices** (`u−g, g−r, r−i, i−z`) and keep them alongside raw bands;
   the colours carry the photometric signal, the redundant raw bands cost little.
2. **Keep, don't clip, the anomalies.** Negative redshifts and out-of-range magnitudes are
   informative synthetic tells — encode them (e.g. an `is_negative_z` flag) rather than
   discarding rows.
3. **Let the model see interactions** — `redshift × colour` and `redshift × spectral_type`
   — to exploit the three distinct cosmological signatures of Figure 4. Gradient-boosted
   trees (LightGBM / XGBoost / CatBoost) get these for free.
4. **Use the categoricals natively** (CatBoost, or target/ordinal encoding) — they are
   strong priors despite their scrambled names.
5. **Add sky position**; it is a genuine, if modest, predictor.
6. **Validate on a per-class basis** (macro-F1, balanced accuracy, confusion matrix) so the
   14 % star minority is not silently sacrificed to the 65 % galaxy majority.

The hardest decisions a model faces are the overlap zones — low-redshift quasars
masquerading as galaxies, and the corrupted near-zero-redshift band — so honest
cross-validation and calibrated probabilities will matter more than any single clever
feature.

<div style="margin-top:26px;padding:14px 18px;border-left:4px solid #1FB6C1;
            background:#F1F6F7;color:#5B5B66;font-size:13px;">
<b>Reproducibility.</b> Every figure in this report is generated by
<code>build_figures.py</code> on the styling in <code>stellar_style.py</code>; this
notebook simply calls those functions and embeds the results. Re-running it top to bottom
regenerates the entire report from the raw <code>train.csv</code>.
</div>
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

with open("Stellar_Classification_EDA.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("notebook written:", len(cells), "cells")

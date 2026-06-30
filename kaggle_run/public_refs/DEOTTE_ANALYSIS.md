# How Deotte gets 0.967–0.970 SINGLE models (S6E6) — study notes, NOT copied

Studied his public notebooks: `xgb-v5`, `cat-v3`, `realmlp-v5`, `nn-v2`, + the survey of the LB-top
"ridge-flip"/"darkness-voting" notebooks. Purpose: understand the gap, decide what (if anything) to borrow.

## TL;DR — two separate stories

1. **The LB-TOP (0.972) is NOT modeling.** Every notebook above ~0.970 (`ridge-flip-...0.97227`,
   `best-public-start-notebook` 0.97214, the many "Ridge Flip" forks) reaches it by **public-LB probing**:
   keep an anchor submission, fit a Ridge regression that predicts the *public-LB-score delta* from which
   rows were flipped, flip ~4 rows, resubmit, keep what raises the PUBLIC score. The base models underneath
   are ordinary. The author of best-public literally writes "never forget the Public Score is 20% of samples"
   and overwrites only the most-ambiguous rows. **This overfits the 20% public slice and will largely
   collapse on the private LB.** We are NOT doing this (violates our CV-over-LB rule + the learning goal).

2. **Deotte's SINGLE models (0.967–0.970 public) ARE legit — and stronger than ours — via heavy
   FEATURE ENGINEERING + fold-safe target encoding at scale.** This is the real, transferable lever.

## What makes Deotte's xgb-v5 (0.96801 public) strong — the actual recipe

His own intro: *"reproduces local experiment EXP3-110… feature set is intentionally capped at **370
selected columns**… GPU-first: cuDF/CuPy feature-eng, **cuML target encoding**, CUDA-hist XGBoost."*
Compare: **our models use ~24 features.** The gap is feature breadth + target-encoding breadth, not the model.

His feature families (all in `add_public_features` / `add_*_artifact_features` / `add_quantile_bin_features`):
- **All 10 color pairs** (we have 7) + **per-band flux** `10^(-0.4*mag)` and flux mean/std/min/max/range.
- **Magnitude shape stats:** mag mean/std/min/max/range, **mag_slope** (linear fit across bands),
  **curvatures** `u-2r+z`, `u-2g+r`, `r-2i+z`, argmin/argmax band.
- **Physical redshift features:** `redshift_abs`, `log1p|z|`, `is_neg`, a **distance-modulus proxy**
  `5*log10(|z|)` and **absolute-magnitude proxies** `mag - distmod` per band (real astronomy — turns
  apparent into absolute mag).
- **Sky geometry done right:** alpha/delta → **sin/cos** and **3D unit vector** `sky_x/y/z`
  (cos δ cos α, …), plus `redshift × sky_xyz`. (We only had coarse rectangular bins / a sky_cell TE.)
- **Color-plane polar coords:** radius+angle of (u_g,g_r) and (r_i,i_z) planes.
- **Calculated categoricals:** he RE-DERIVES `spectral_type_calc` from (g,r) and `galaxy_population_calc`
  from (u,r) — i.e. reconstructs the synthetic-prior labels from the magnitudes, then crosses them.
- **MANY crossed categoricals** then **target-encoded**: `redshift_phys_bin × g_r_color_bin`,
  `× spectral`, `× pop`, `spectral × pop`, calc×calc, etc.
- **"Artifact" features** — the dataset is SYNTHETIC, so he bins on **floor(raw_value)** and
  **floor(value*scale)** (e.g. alpha_deg5, redshift_tenth, u_g_half) and crosses them. These catch the
  generator's low-frequency quantization artifacts — a synthetic-data exploit, fully legit.
- **Quantile bins** at q∈{16,64,256} on every raw+color col, then crossed (alpha64×delta64,
  u_g64×g_r64, redshift64×mag_mean64) → more high-cardinality cats to target-encode.
- **Fold-safe target encoding** (his `## Fold-Safe Target Encoding` section, cuML) of ALL those cat
  cols — one-vs-rest P(class|cat), fit inside each fold. Same principle as our `TargetEncoderCV`, but
  applied to **dozens** of engineered+crossed+artifact categoricals, not just 2.

**So the 370 columns = ~50 numeric eng feats + a large bank of TARGET-ENCODED crossed/artifact/quantile
categoricals.** The model (XGBoost, GPU hist) is standard; the lift is the feature bank.

## Why this matters for US (the honest read)

- Our session already proved on THIS data that **the sky-cell TARGET-ENCODING is the single biggest
  signal** and plain colour math is redundant. Deotte's recipe is the *industrial-scale version of exactly
  that insight*: he target-encodes a LARGE bank of crossed/binned/artifact categoricals. His sky sin/cos +
  3D vector and his absolute-mag (distmod) proxies are the two physically-motivated numeric ideas we do NOT
  have and that are most likely to add real signal.
- It's a **single 5-fold model at 0.968** — same true accuracy band as ours once you account for the
  ~0.010 CV↔LB offset (his 0.96801 PUBLIC ≈ our ~0.968 PUBLIC-equivalent / our CV ~0.969). He is NOT in a
  different accuracy universe; the LB-top *gap* is the flip-probing, not his model.

## Candidate borrows (legit, CV-validated, NOT yet applied — user wants to learn first)

Ranked by expected value, all to be added to a `rich2`/`raw_sky2` feature set and accepted ONLY if OOF-CV
rises (our hard rule):
1. **Sky geometry: alpha/delta → sin/cos + 3D unit vector `sky_xyz`** (cheap, physical, we lack it).
2. **Absolute-magnitude proxies:** distmod `5*log10(|z|)`, `mag_b - distmod` per band.
3. **Artifact bins:** floor(raw) and floor(value*scale) crossed categoricals → target-encode (synthetic
   -data exploit; aligns with our "sky-cell TE is the signal" finding — more TE'd cats).
4. **Calculated categoricals** `spectral_calc`/`pop_calc` from magnitudes, crossed + TE'd.
5. **Quantile-bin crosses** target-encoded (q=64 of alpha×delta, color×color).
6. Flux features + mag shape stats (mag_slope, curvatures) — cheap numeric adds.

NOT borrowing: the ridge-flip / darkness-voting post-processing (public-slice overfit; against our rules).

> Decision (user, 2026-06-23): STUDY only for now — understand the technique before importing. The above
> is the menu for a future "feature-eng push" phase if we choose to climb CV legitimately. See
> [[sky-cell-te-is-the-signal]], LEARNINGS.md.

---

## 📚 TODO — TEACHING SESSION: walk the user through Deotte's features vs ours (user requested 2026-06-23)
When we pick this up, do a side-by-side **teaching** comparison (the user explicitly wants to LEARN this,
not just copy). Structure it as a table: **his feature → what it captures → do we have it? → why it helps
HERE (esp. the synthetic-data angle).**

Key teaching points the user flagged as surprising / wants to understand:
- **Why feature BREADTH helps so much on ARTIFICIAL data** (counterintuitive). The reason: synthetic data
  has *generator fingerprints* real data lacks — (a) **quantization artifacts** the `art_*` floor-bins
  exploit (the simulator rounds/bins internally), and (b) **reconstructible label rules** — his
  `spectral_type_calc`/`galaxy_population_calc` literally RE-DERIVE the synthetic prior labels from the
  magnitudes, because a generator computed them from a formula. On real telescope data neither exists, so
  breadth would help LESS. So: breadth pays MORE on synthetic data, not less.
- **The 0.010 CV↔LB gap means his singles are GENUINELY better models than ours** (not just public-slice
  luck) — name this honestly when teaching.
- Map each of OUR features (the 24 in data.py `full`, + `rich` sky-cell TE, + `raw_sky`) to his, mark what
  we're missing, and rank by likely CV gain IF we did a feature-eng push. Tie back to our own proven
  finding that the sky-cell TE was the biggest lever (his recipe = that insight at scale).
- Decide then whether to actually run a `rich2` feature-eng phase or stay on our current path.

Our current feature inventory to compare against lives in `src/data.py::build_features` (feature_set =
full / raw / raw_sky / raw_sky_fine|coarse / rich / mags_only / colours / poly).

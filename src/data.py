"""Data loading + feature engineering, grounded in the EDA insights.

Two kinds of features:
  * "Static" features computable per-row without seeing the target — built once by
    build_features(). Safe to compute on the whole frame (no leakage).
  * Fold-wise target/count encodings of categoricals — these DO see the target, so they
    must be fit inside each fold. Use TargetEncoderCV for that (see below).

EDA facts encoded here (see eda/ and CLAUDE.md):
  - colour indices (u-g, g-r, r-i, i-z) beat raw magnitudes
  - redshift is top feature but corrupted: keep negatives, flag is_negative_z
  - redshift x colour interaction is class-specific (Hubble); add explicit products
  - sky position (alpha/delta) carries QSO signal; add coarse sky bins
  - categoricals are synthetic priors with inverted names -> encode as learned priors
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .config import (
    TRAIN_CSV, TEST_CSV, TARGET, CLASS_TO_IDX, CLASSES, N_CLASSES, MAG_COLS, COORD_COLS,
    CAT_COLS, ID_COL, ORIGINAL_CSV,
)


# ---------------------------------------------------------------------------
# Deotte-faithful calculated categoricals (re-derive synthetic priors from colour).
# Same thresholds as his xgb-v5 so they align with the original-prior features below.
# ---------------------------------------------------------------------------
def spectral_type_calc(g, r):
    """r-g binned to {M, G/K, A/F, O/B} (Deotte's cut points)."""
    return pd.cut(r - g, [-np.inf, -1, -0.5, 0, np.inf],
                  labels=["M", "G/K", "A/F", "O/B"]).astype(str)


def galaxy_population_calc(u, r):
    """u-r binned to {Blue_Cloud, Red_Sequence} (Deotte's cut point 2.2)."""
    return pd.cut(u - r, [-np.inf, 2.2, np.inf],
                  labels=["Blue_Cloud", "Red_Sequence"]).astype(str)


# ---------------------------------------------------------------------------
# Original-SDSS prior features (a 2nd prior from REAL labels — Deotte's strongest borrow).
# ---------------------------------------------------------------------------
_ORIG_CACHE = None


def _load_original():
    """The original fedesoriano SDSS data with re-derived spectral/pop cats. Cached.
    Returns None if the dataset isn't attached (callers degrade gracefully)."""
    global _ORIG_CACHE
    if _ORIG_CACHE is not None:
        return _ORIG_CACHE
    if ORIGINAL_CSV is None:
        return None
    o = pd.read_csv(ORIGINAL_CSV)
    o = o[[c for c in MAG_COLS + COORD_COLS + ["redshift", TARGET] if c in o.columns]].copy()
    o["spectral_type"] = spectral_type_calc(o["g"], o["r"])      # original lacks these synthetic
    o["galaxy_population"] = galaxy_population_calc(o["u"], o["r"])  # cols → re-derive same as comp
    o["_y"] = o[TARGET].map(CLASS_TO_IDX)
    _ORIG_CACHE = o
    return o


def add_original_prior_features(out: pd.DataFrame, df: pd.DataFrame, cat_key_fns: dict):
    """For each named categorical, add count + per-class rate computed on the ORIGINAL real-labelled
    SDSS data, mapped onto our rows by the SAME category key. This is a prior from a DIFFERENT
    dataset → leakage-free w.r.t. our CV folds (Deotte's `add_original_prior_features`).

    `cat_key_fns`: {feature_name: callable(frame)->str Series} so we build the identical key on the
    original frame and on our frame. No-op if the original dataset isn't attached.
    """
    orig = _load_original()
    if orig is None:
        return out
    prior = np.bincount(orig["_y"].to_numpy(), minlength=N_CLASSES).astype(float)
    prior /= max(prior.sum(), 1.0)
    yoh = np.eye(N_CLASSES)[orig["_y"].to_numpy()]
    for name, keyfn in cat_key_fns.items():
        ok = keyfn(orig).astype(str).values
        tmp = pd.DataFrame(yoh, columns=[f"c{k}" for k in range(N_CLASSES)])
        tmp["k"] = ok
        grp = tmp.groupby("k")
        cnt = grp.size()
        rate = grp[[f"c{k}" for k in range(N_CLASSES)]].mean()
        mk = keyfn(df).astype(str).values
        ser = pd.Series(mk)
        out[f"orig_{name}_count"] = np.log1p(ser.map(cnt).fillna(0.0).to_numpy())
        for k in range(N_CLASSES):
            mapped = ser.map(rate[f"c{k}"]).fillna(prior[k]).to_numpy()
            out[f"orig_{name}_prior_{CLASSES[k]}"] = mapped.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    return train, test


def get_y(train: pd.DataFrame) -> np.ndarray:
    """Integer-encoded target in CLASSES order (0=GALAXY,1=QSO,2=STAR)."""
    return train[TARGET].map(CLASS_TO_IDX).to_numpy()


# ---------------------------------------------------------------------------
# Static feature engineering (no target)
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame, feature_set: str = "full") -> pd.DataFrame:
    """Return a numeric feature frame. Categoricals left as raw strings in CAT_COLS
    for the caller to either one-hot, ordinal-encode, or target-encode per fold.

    feature_set selects column groups — the Tier-4 decorrelation lever (same learner on
    DIFFERENT features makes DIFFERENT errors -> helps the blend):
      'full'      : everything (default; what all current models use)
      'raw'       : ONLY the as-given dataset columns — u,g,r,i,z,alpha,delta,redshift + the
                    two cats. ZERO derived features. The minimal basis: tests whether our
                    engineered features HELP or just add correlated noise (fewer feats can win),
                    and is maximally decorrelated from the engineered-feature pool.
      'mags_only' : raw u,g,r,i,z + redshift + cats (no colour indices/interactions/sky)
      'colours'   : colour indices + redshift(+log/flag) + cats (no raw mags, no sky)
      'poly'      : full + extra ratio/squared mag features (a richer space)
      'rich'      : full + NEW signal (fine sky-cell TE, non-linear redshift, more
                    z x colour + z x mag interactions) — the STRENGTH lever, not just
                    decorrelation. Adds a `sky_cell` CATEGORY that the trainer target-encodes
                    in-fold (leakage-safe) and then drops, so no model sees the raw string.
      'rawsky2'   : raw_sky + the 3 highest-EV Deotte-study adds (2026-06-24 feature-eng push,
                    each EDA-validated in eda/feature_groups/): absolute-magnitude proxies
                    (distmod, mag-distmod), the sky 3D unit vector (sky_x/y/z + z×sky), and a
                    bank of ARTIFACT floor-bin categoricals (floor(raw)/floor(raw*scale)) that
                    the trainer target-encodes in-fold — the synthetic-data quantization exploit,
                    i.e. 'sky_cell, generalized'. NO colour math (proven net-harmful).
    """
    X = pd.DataFrame(index=df.index)

    # raw magnitudes (trees can use them; linear models may prefer colours only)
    for c in MAG_COLS:
        X[c] = df[c]

    # colour indices (adjacent-band differences) — the strong features
    X["u_g"] = df["u"] - df["g"]
    X["g_r"] = df["g"] - df["r"]
    X["r_i"] = df["r"] - df["i"]
    X["i_z"] = df["i"] - df["z"]
    # a couple of wider baselines
    X["u_r"] = df["u"] - df["r"]
    X["g_i"] = df["g"] - df["i"]
    X["u_z"] = df["u"] - df["z"]

    # redshift + anomaly flag (KEEP negatives — do not clip)
    X["redshift"] = df["redshift"]
    X["is_negative_z"] = (df["redshift"] < 0).astype(np.int8)
    # log1p of shifted redshift to tame the long tail for linear/NN models
    X["redshift_log1p"] = np.log1p(df["redshift"].clip(lower=0))

    # redshift x colour interactions (class-specific Hubble signal)
    X["z_x_gr"] = df["redshift"] * X["g_r"]
    X["z_x_ri"] = df["redshift"] * X["r_i"]
    X["z_x_ug"] = df["redshift"] * X["u_g"]

    # sky position + coarse bins (QSO fraction varies across the sky)
    for c in COORD_COLS:
        X[c] = df[c]
    X["alpha_bin"] = (df["alpha"] // 30).astype(np.int16)   # 12 bins over 0..360
    X["delta_bin"] = ((df["delta"] + 90) // 15).astype(np.int16)

    # carry raw categoricals through for the caller to encode
    for c in CAT_COLS:
        X[c] = df[c].astype("category")

    if feature_set == "full":
        return X

    colour_cols = ["u_g", "g_r", "r_i", "i_z", "u_r", "g_i", "u_z"]
    z_cols = ["redshift", "is_negative_z", "redshift_log1p"]
    inter_cols = ["z_x_gr", "z_x_ri", "z_x_ug"]
    sky_cols = COORD_COLS + ["alpha_bin", "delta_bin"]

    if feature_set == "raw":
        # ONLY the columns present in the original CSV — no colours, interactions, flags, bins.
        keep = list(MAG_COLS) + list(COORD_COLS) + ["redshift"] + list(CAT_COLS)
        return X[keep]
    if feature_set in ("raw_sky", "raw_sky_fine", "raw_sky_coarse"):
        # ISOLATION EXPERIMENT: the 10 raw CSV cols + ONLY the fine sky_cell category.
        # Hypothesis: the ENTIRE `rich` gain over `raw` is the sky-cell TARGET-encoding (the one
        # feature derived from the TARGET, which trees can't reconstruct), NOT the colour/z math.
        # raw≈full proved colours/interactions are redundant; if raw_sky ≈ rich this attributes the
        # whole gain to the sky-cell TE → drop all colour/interaction feat-eng as dead weight.
        # The trainer auto-detects `sky_cell` (a category beyond CAT_COLS), target-encodes it in-fold
        # (leakage-safe) and drops the raw string — same path as `rich`.
        # The _fine/_coarse variants sweep the GRID RESOLUTION — the priority-2 TE-push lever. A finer
        # grid captures sharper sky structure but has fewer rows/cell (noisier TE, leans on smoothing);
        # coarser is the opposite. The smoothing in TargetEncoderCV (default 20) is the regulariser.
        a_div, d_div = {"raw_sky": (10, 5),          # 36 x 36
                        "raw_sky_fine": (5, 2.5),    # 72 x 72  (finer)
                        "raw_sky_coarse": (20, 10)   # 18 x 18  (coarser)
                        }[feature_set]
        keep = list(MAG_COLS) + list(COORD_COLS) + ["redshift"] + list(CAT_COLS)
        out = X[keep].copy()
        a_cell = (df["alpha"] // a_div).astype(int)
        d_cell = ((df["delta"] + 90) // d_div).astype(int)
        out["sky_cell"] = (a_cell.astype(str) + "_" + d_cell.astype(str)).astype("category")
        return out
    if feature_set in ("rawsky2", "rawsky2_fine", "rawsky2_coarse"):
        # ── FEATURE-ENG PUSH (2026-06-24) ───────────────────────────────────────────────
        # The proven-lean `raw_sky` basis + the THREE highest-EV adds from the Deotte study,
        # each VISUALLY validated to separate the classes (see eda/feature_groups/*.png):
        #   (4) absolute-magnitude proxy   — distmod isolates STAR, abs-mag stratifies all 3
        #   (5) sky 3D unit vector         — fixes the α-wrap our linear bins break
        #   (6) artifact floor-bins (TE'd) — synthetic-data quantization grid = "sky_cell, generalized"
        # Everything that build_features emits as a `category` dtype here is auto target-encoded
        # IN-FOLD by the trainer (leakage-safe) and then dropped — same path `sky_cell` uses.
        # NO colour/interaction math (proven net-harmful: rawsky 0.96874 > rich 0.96822).
        # The _fine/_coarse variants ONLY change the sky_cell grid divisor (the proven
        # multi-resolution DECORRELATION lever — same solo acc, different errors that stack
        # in the blend, +0.00024 on plain raw_sky). Everything else is identical.
        z = df["redshift"]
        out = X[list(MAG_COLS) + list(COORD_COLS) + ["redshift"] + list(CAT_COLS)].copy()

        # --- the proven sky-cell TE (default 36×36; _fine 72×72; _coarse 18×18) ---
        a_div, d_div = {"rawsky2": (10, 5),
                        "rawsky2_fine": (5, 2.5),
                        "rawsky2_coarse": (20, 10)}[feature_set]
        a_cell = (df["alpha"] // a_div).astype(int)
        d_cell = ((df["delta"] + 90) // d_div).astype(int)
        out["sky_cell"] = (a_cell.astype(str) + "_" + d_cell.astype(str)).astype("category")

        # --- (4) absolute-magnitude proxies (real astronomy; |z| keeps negatives per rule) ---
        az = z.abs()
        distmod = 5.0 * np.log10(az.clip(lower=1e-6))      # distance-modulus proxy
        out["distmod"] = distmod
        for b in MAG_COLS:                                  # apparent→absolute per band
            out[f"absmag_{b}"] = df[b] - distmod

        # --- (5) sky 3D unit vector (continuous; no wrap-around discontinuity) ---
        a_rad = np.deg2rad(df["alpha"]); d_rad = np.deg2rad(df["delta"])
        out["sky_x"] = np.cos(d_rad) * np.cos(a_rad)
        out["sky_y"] = np.cos(d_rad) * np.sin(a_rad)
        out["sky_z"] = np.sin(d_rad)
        # redshift × sky direction — lets the sky geometry modulate the top feature
        out["z_x_skyx"] = z * out["sky_x"]
        out["z_x_skyy"] = z * out["sky_y"]
        out["z_x_skyz"] = z * out["sky_z"]

        # --- (6) artifact floor-bin CATEGORICALS → target-encoded in-fold (the headline exploit) ---
        # Synthetic data quantizes internally; binning on floor(raw)/floor(raw*scale) catches the
        # generator grid. Emitted as `category` so the trainer TEs+drops them automatically.
        art = {
            "art_alpha1":  np.floor(df["alpha"]).astype(int),            # 1° RA bins
            "art_delta1":  np.floor(df["delta"]).astype(int),            # 1° Dec bins
            "art_z_t":     np.floor(z * 10).astype(int),                 # redshift tenths
            "art_z_h":     np.floor(z * 100).astype(int),                # redshift hundredths
            "art_ug_h":    np.floor((df["u"] - df["g"]) * 2).astype(int),  # (u−g) half-steps
            "art_gr_h":    np.floor((df["g"] - df["r"]) * 2).astype(int),  # (g−r) half-steps
            "art_r1":      np.floor(df["r"]).astype(int),                # r magnitude integer bins
        }
        for name, col in art.items():
            out[name] = col.astype(str).astype("category")
        return out
    if feature_set in ("rawsky3", "rawsky3_fine", "rawsky3_coarse"):
        # ── FEATURE-ENG PUSH v2 (2026-06-26): "one strong own model" ────────────────────
        # rawsky2 (proven) + the REMAINING Deotte-study groups + 2 NEW own ideas. Goal: a
        # Deotte-grade ~150-col feature bank to rival the external ~0.969 singles. Everything
        # emitted as `category` is auto target-encoded IN-FOLD (leakage-safe) then dropped (or
        # kept native for CatBoost); numerics pass straight through. See scratchpad design doc +
        # DEOTTE_ANALYSIS.md. The _fine/_coarse variants only change the sky_cell grid divisor.
        base = {"rawsky3": "rawsky2", "rawsky3_fine": "rawsky2_fine",
                "rawsky3_coarse": "rawsky2_coarse"}[feature_set]
        out = build_features(df, base)            # reuse the whole proven rawsky2 frame (DRY)
        z = df["redshift"]
        u, g, r, i_, zz = (df[c] for c in MAG_COLS)

        def qbin(s, q=64):
            """Quantile bin -> integer code (high-card cat seed). Global binning is leakage-free
            (uses only the feature distribution, not y); the TE that consumes it is in-fold."""
            return pd.qcut(s.rank(method="first"), q, labels=False, duplicates="drop")

        # ── Deotte group 1: CALCULATED CATEGORICALS (re-derive synthetic priors from colour) ──
        # The synthetic spectral_type / galaxy_population are functions of magnitudes; re-derive them
        # with Deotte's EXACT cut points (so they align with the original-prior features) and cross+TE.
        spec_calc = spectral_type_calc(g, r)     # r-g -> {M,G/K,A/F,O/B}
        pop_calc = galaxy_population_calc(u, r)   # u-r -> {Blue_Cloud,Red_Sequence}
        out["calc_spectral"] = spec_calc.astype("category")
        out["calc_pop"] = pop_calc.astype("category")
        out["calc_spec_x_pop"] = (spec_calc + "__" + pop_calc).astype("category")

        # ── Deotte group 2: QUANTILE-BIN CROSSES (q=64), TE'd — generator-grid cats ──
        aq = qbin(df["alpha"], 64); dq = qbin(df["delta"], 64)
        ugq = qbin(u - g, 64); grq = qbin(g - r, 64)
        zq = qbin(z, 64); magmean = (u + g + r + i_ + zz) / 5.0; mmq = qbin(magmean, 64)
        out["x_sky64"]    = (aq.astype(str) + "_" + dq.astype(str)).astype("category")
        out["x_colcol64"] = (ugq.astype(str) + "_" + grq.astype(str)).astype("category")
        out["x_zmag64"]   = (zq.astype(str) + "_" + mmq.astype(str)).astype("category")
        # z×colour as a categorical cross (the Hubble interaction, TE'd)
        out["x_z_gr"]     = (zq.astype(str) + "_" + grq.astype(str)).astype("category")

        # ── Deotte group 3: FLUX + MAG-SHAPE numerics (cheap, physical) ──
        mags = np.vstack([u.values, g.values, r.values, i_.values, zz.values]).T  # (n,5)
        flux = np.power(10.0, -0.4 * mags)
        out["flux_mean"] = flux.mean(1); out["flux_std"] = flux.std(1)
        out["flux_range"] = flux.max(1) - flux.min(1)
        out["mag_mean"] = mags.mean(1); out["mag_std"] = mags.std(1)
        out["mag_range"] = mags.max(1) - mags.min(1)
        out["mag_argmin"] = mags.argmin(1).astype(np.int8)
        out["mag_argmax"] = mags.argmax(1).astype(np.int8)
        # mag_slope: least-squares slope across the 5 ordered bands (per row)
        xb = np.arange(5.0); xb -= xb.mean()
        out["mag_slope"] = (mags - mags.mean(1, keepdims=True)) @ xb / (xb @ xb)
        # spectral curvatures (2nd-difference shapes)
        out["curv_urz"] = u.values - 2 * r.values + zz.values
        out["curv_ugr"] = u.values - 2 * g.values + r.values
        out["curv_riz"] = r.values - 2 * i_.values + zz.values

        # ── Deotte group 4+5: COLOUR PAIRS (10) + colour-plane POLAR coords (numeric) ──
        # rawsky2 deliberately had NO colour math (net-harmful for GBDT-on-rawsky); but as numerics
        # for cat/ET/nets + as polar coords they may help (CV is the arbiter — hard rule).
        cols5 = {"u": u, "g": g, "r": r, "i": i_, "z": zz}
        names = list(cols5)
        for a_i in range(5):
            for b_i in range(a_i + 1, 5):
                an, bn = names[a_i], names[b_i]
                out[f"col_{an}{bn}"] = cols5[an].values - cols5[bn].values
        ug = (u - g).values; gr = (g - r).values; ri = (r - i_).values; iz = (i_ - zz).values
        out["polr_ug_gr"] = np.hypot(ug, gr); out["polang_ug_gr"] = np.arctan2(gr, ug)
        out["polr_ri_iz"] = np.hypot(ri, iz); out["polang_ri_iz"] = np.arctan2(iz, ri)

        # ── NEW OWN IDEA A: per-sky-cell redshift CONTEXT (numeric; leakage-free — uses z not y) ──
        # The Hubble relation is sky-position dependent; a cell's typical redshift is a strong
        # CONTEXT feature distinct from the class-TE. Global agg over train+test is safe (no target).
        cell = out["sky_cell"].astype(object)
        cdf = pd.DataFrame({"cell": cell.values, "z": z.values})
        gmean = cdf.groupby("cell")["z"].transform("mean")
        gstd = cdf.groupby("cell")["z"].transform("std").fillna(0.0)
        out["cell_z_mean"] = gmean.values
        out["cell_z_std"] = gstd.values
        out["cell_z_resid"] = (z.values - gmean.values)     # how anomalous is z FOR this sky cell

        # ── NEW OWN IDEA B: kNN-density proxy via 4D quantile-bin COUNT (cheap; leakage-free) ──
        # "How crowded is this point in colour-redshift space" — mimics fachri's strong cat_knn_density
        # without a real 577k kNN. Count of rows sharing the (ug16,gr16,z16,r16) bin. Count uses only
        # features (not y) so a global count is leakage-safe; emit log1p as a smooth numeric.
        ug16 = qbin(u - g, 16); gr16 = qbin(g - r, 16); z16 = qbin(z, 16); r16 = qbin(r, 16)
        key = (ug16.astype(str) + "_" + gr16.astype(str) + "_" + z16.astype(str)
               + "_" + r16.astype(str))
        out["dens_cr"] = np.log1p(key.map(key.value_counts()).values.astype(np.float32))
        return out
    if feature_set == "rawsky3_wide":
        # ── DEOTTE-SCALE feature bank (2026-06-26) — match his ~370 cols to test the
        # "breadth pays on synthetic data" thesis HONESTLY. rawsky3 (~100 cols) + a WIDE
        # categorical bank: MULTI-RESOLUTION quantile bins q∈{16,64,256} on every raw+colour
        # col, plus the full cross set + artifact crosses. Every extra cat is auto TE'd in-fold
        # (leakage-safe) → ~100 cats → ~300 TE cols (raw strings dropped). L2/CV prune redundancy;
        # cost is just wider matrices (~700MB train @ float32, fine on Kaggle). NOT for memory-
        # tight local runs. See DEOTTE_ANALYSIS.md line 48: 370 = ~50 numeric + a large TE'd cat bank.
        out = build_features(df, "rawsky3")          # the curated ~100-col base (DRY)
        z = df["redshift"]
        u, g, r, i_, zz = (df[c] for c in MAG_COLS)

        def qb(s, q):
            return pd.qcut(s.rank(method="first"), q, labels=False, duplicates="drop").astype("int32")

        # base 1-D columns to quantize at multiple resolutions (raw + colours + physical)
        base_cols = {
            "alpha": df["alpha"], "delta": df["delta"], "z": z,
            "u": u, "g": g, "r": r, "i": i_, "zz": zz,
            "ug": u - g, "gr": g - r, "ri": r - i_, "iz": i_ - zz,
            "ur": u - r, "gi": g - i_, "uz": u - zz,
            "magmean": (u + g + r + i_ + zz) / 5.0,
        }
        RES = (16, 64, 256)        # multi-resolution (Deotte's q∈{16,64,256})
        codes = {}                 # (name,res) -> int code series, reused for crosses
        for nm, s in base_cols.items():
            for q in RES:
                c = qb(s, q); codes[(nm, q)] = c
                # the single-column quantile bin as its own TE'd cat (multi-resolution decorrelation)
                out[f"q{q}_{nm}"] = c.astype(str).astype("category")

        def cross(a, b, q):
            ca, cb = codes[(a, q)], codes[(b, q)]
            return (ca.astype(str) + "_" + cb.astype(str)).astype("category")

        # crosses at EACH resolution (the high-card generator-grid cats — the real breadth)
        for q in RES:
            out[f"x{q}_sky"]    = cross("alpha", "delta", q)    # sky grid
            out[f"x{q}_colcol"] = cross("ug", "gr", q)          # colour-colour plane
            out[f"x{q}_colcol2"] = cross("ri", "iz", q)         # second colour plane
            out[f"x{q}_zgr"]    = cross("z", "gr", q)           # Hubble (z×colour)
            out[f"x{q}_zmag"]   = cross("z", "magmean", q)      # z×brightness
            out[f"x{q}_zr"]     = cross("z", "r", q)            # z×r (abs-mag proxy cat)

        # artifact-bin CROSSES (rawsky2 had the singles; here cross them — Deotte's alpha5×… style)
        af = {
            "a1": np.floor(df["alpha"]).astype(int), "d1": np.floor(df["delta"]).astype(int),
            "zt": np.floor(z * 10).astype(int), "zh": np.floor(z * 100).astype(int),
            "ugh": np.floor((u - g) * 2).astype(int), "grh": np.floor((g - r) * 2).astype(int),
        }
        for (na, nb) in [("a1", "d1"), ("zt", "grh"), ("zh", "ugh"), ("zt", "ugh")]:
            out[f"xa_{na}_{nb}"] = (af[na].astype(str) + "_" + af[nb].astype(str)).astype("category")

        # ── ORIGINAL-SDSS PRIOR FEATURES (Deotte's strongest borrow: a 2nd prior from REAL labels) ──
        # For each meaningful low-card cat, add count + P(class) computed on the original (real-labelled)
        # SDSS data, mapped by the SAME key. Leakage-free (separate dataset). No-op if not attached.
        # Keys must be rebuildable identically on the original frame — so use raw cols / re-derived cats.
        key_fns = {
            "spectral":   lambda d: spectral_type_calc(d["g"], d["r"]),
            "pop":        lambda d: galaxy_population_calc(d["u"], d["r"]),
            "spec_x_pop": lambda d: spectral_type_calc(d["g"], d["r"]) + "__" + galaxy_population_calc(d["u"], d["r"]),
            "art_z_t":    lambda d: np.floor(d["redshift"] * 10).astype(int).astype(str),
            "art_gr_h":   lambda d: np.floor((d["g"] - d["r"]) * 2).astype(int).astype(str),
            "zt_x_grh":   lambda d: (np.floor(d["redshift"] * 10).astype(int).astype(str) + "_"
                                     + np.floor((d["g"] - d["r"]) * 2).astype(int).astype(str)),
        }
        out = add_original_prior_features(out, df, key_fns)
        return out
    if feature_set == "mags_only":
        keep = list(MAG_COLS) + z_cols + list(CAT_COLS)
        return X[keep]
    if feature_set == "colours":
        keep = colour_cols + z_cols + inter_cols + list(CAT_COLS)
        return X[keep]
    if feature_set == "poly":
        # add ratio + squared magnitude features for a richer (decorrelated) space
        for a, b in [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("u", "z")]:
            X[f"ratio_{a}_{b}"] = df[a] / (df[b] + 1e-6)
        for c in MAG_COLS:
            X[f"{c}_sq"] = df[c] ** 2
        return X
    if feature_set == "rich":
        # 'rich' = 'full' superset + NEW signal aimed at STRENGTH (not just decorrelation).
        # All grounded in the EDA (see CLAUDE.md / eda/):
        z = df["redshift"]

        # (1) Non-linear redshift — the Hubble relation is CURVED, not linear, and it is
        #     class-specific. Trees approximate curvature with many splits; giving the term
        #     explicitly helps both the splits and the linear/NN members of the blend.
        X["redshift_sq"] = z * z
        X["z_log_x_gr"] = X["redshift_log1p"] * X["g_r"]
        X["z_log_x_ri"] = X["redshift_log1p"] * X["r_i"]

        # (2) More redshift x colour interactions (only u-g/r-i/g-r existed before).
        X["z_x_iz"] = z * X["i_z"]
        X["z_x_uz"] = z * X["u_z"]

        # (3) redshift x magnitude — an absolute-magnitude proxy (apparent mag shifts with z).
        X["z_x_r"] = z * df["r"]
        X["z_x_i"] = z * df["i"]

        # (4) FINE sky cell as a categorical -> the trainer target-encodes it IN-FOLD
        #     (leakage-safe) then drops the raw string. The EDA showed QSO fraction swings
        #     0->40% across the sky; the coarse 12x12 bins are too blunt to capture it.
        a_cell = (df["alpha"] // 10).astype(int)            # 36 bins over 0..360
        d_cell = ((df["delta"] + 90) // 5).astype(int)      # 36 bins over -90..90
        X["sky_cell"] = (a_cell.astype(str) + "_" + d_cell.astype(str)).astype("category")

        return X
    raise ValueError(f"unknown feature_set={feature_set!r}")


# ---------------------------------------------------------------------------
# Leakage-safe fold-wise target encoding
# ---------------------------------------------------------------------------
class TargetEncoderCV:
    """Smoothed one-vs-rest target encoding of a categorical, fit per fold.

    For a 3-class target we emit one encoded column per class (P(class | category)),
    smoothed toward the global class prior. Fitting happens on the fold's TRAIN rows
    only; transforming the held-out rows uses those statistics -> no leakage.

    Usage inside a fold:
        te = TargetEncoderCV(cols, n_classes, smoothing=20.0)
        te.fit(X_tr[cols], y_tr)
        enc_tr = te.transform(X_tr[cols]); enc_val = te.transform(X_val[cols])
    For the final test encode, fit on the FULL train (call once outside the fold loop).
    """

    def __init__(self, cols, n_classes: int, smoothing: float = 20.0):
        self.cols = list(cols)
        self.n_classes = n_classes
        self.smoothing = smoothing
        self.prior_ = None              # np.ndarray (n_classes,)
        self.maps_ = {}                 # col -> {category: np.ndarray(n_classes,)}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TargetEncoderCV":
        y = np.asarray(y)
        onehot = np.eye(self.n_classes)[y]                     # (n, n_classes)
        self.prior_ = onehot.mean(axis=0)
        self.maps_ = {}
        for c in self.cols:
            df = pd.DataFrame(onehot, index=X.index)
            df["__cat__"] = X[c].astype(object).values
            grp = df.groupby("__cat__")
            counts = grp.size().to_numpy().reshape(-1, 1)       # (k,1)
            sums = grp[list(range(self.n_classes))].sum().to_numpy()  # (k,n_classes)
            # smoothed posterior toward the global prior
            enc = (sums + self.smoothing * self.prior_) / (counts + self.smoothing)
            self.maps_[c] = dict(zip(grp.size().index.tolist(), enc))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self.prior_ is not None, "call fit() first"
        out = {}
        for c in self.cols:
            m = self.maps_[c]
            arr = np.vstack([m.get(v, self.prior_) for v in X[c].astype(object).values])
            for k in range(self.n_classes):
                out[f"te_{c}_{k}"] = arr[:, k]
        return pd.DataFrame(out, index=X.index)

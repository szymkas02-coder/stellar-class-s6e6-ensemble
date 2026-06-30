"""
build_figures.py
================
Generates every figure for the Stellar Classification EDA as a stand-alone
PNG into eda/figures/. This is the iteration harness: run it, inspect the PNGs,
refine, repeat. The validated plotting logic is then transcribed into the
notebook (eda/Stellar_Classification_EDA.ipynb).
"""
from __future__ import annotations
import warnings, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats

import stellar_style as ss
from stellar_style import CLASS_COLORS, CLASS_ORDER, INK, SUBINK, FAINT, ACCENT, CANVAS

warnings.filterwarnings("ignore")
ss.apply_style()

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
RNG = np.random.default_rng(7)

# --------------------------------------------------------------------------- #
#  Load + feature engineering
# --------------------------------------------------------------------------- #
DATA = "../data/playground-series-s6e6/train.csv"
df = pd.read_csv(DATA)
BANDS = ["u", "g", "r", "i", "z"]
COLOR_PAIRS = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]
for a, b in COLOR_PAIRS:
    df[f"{a}-{b}"] = df[a] - df[b]
COLORS = [f"{a}-{b}" for a, b in COLOR_PAIRS]

# convenience subsamples for heavy scatter plots
def subsample(frame, n=45000, seed=7):
    if len(frame) <= n:
        return frame
    return frame.sample(n, random_state=seed)

def class_handles():
    return [Patch(facecolor=CLASS_COLORS[c], edgecolor="none", label=c) for c in CLASS_ORDER]

def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


# =========================================================================== #
#  FIGURE 1 — Class composition & imbalance
# =========================================================================== #
def fig1():
    counts = df["class"].value_counts().reindex(CLASS_ORDER)
    frac = counts / counts.sum() * 100

    fig = plt.figure(figsize=(12, 5.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28,
                           left=0.07, right=0.97, top=0.7, bottom=0.13)

    # (a) horizontal bar with embedded counts
    axA = fig.add_subplot(gs[0])
    ypos = np.arange(len(CLASS_ORDER))[::-1]
    bars = axA.barh(ypos, counts.values, color=[CLASS_COLORS[c] for c in CLASS_ORDER],
                    height=0.62, edgecolor="white", linewidth=1.2)
    axA.set_yticks(ypos); axA.set_yticklabels(CLASS_ORDER, fontweight="bold")
    axA.set_xlabel("Number of objects in training set")
    axA.xaxis.set_major_formatter(lambda x, _: f"{x/1000:.0f}k")
    for y, c in zip(ypos, CLASS_ORDER):
        axA.text(counts[c] + counts.max()*0.012, y,
                 f"{counts[c]:,}  ·  {frac[c]:.1f}%",
                 va="center", ha="left", fontsize=10.5, color=INK, fontweight="medium")
    axA.set_xlim(0, counts.max()*1.22)
    axA.grid(axis="y", visible=False)
    axA.set_title("(a)  Absolute composition", loc="left", fontsize=12)

    # (b) waffle / unit-square mosaic to make imbalance visceral
    axB = fig.add_subplot(gs[1])
    GRID = 20  # 400 cells = 100%
    cells = np.zeros((GRID, GRID), dtype=object)
    seq = []
    for c in CLASS_ORDER:
        seq += [c] * int(round(frac[c]/100 * GRID*GRID))
    seq += [CLASS_ORDER[0]] * (GRID*GRID - len(seq))  # rounding fill
    seq = np.array(seq[:GRID*GRID])
    for idx, c in enumerate(seq):
        rr, cc = divmod(idx, GRID)
        axB.add_patch(plt.Rectangle((cc, GRID-1-rr), 0.9, 0.9,
                                    facecolor=CLASS_COLORS[c], edgecolor=CANVAS, lw=0.6))
    axB.set_xlim(-0.3, GRID+0.3); axB.set_ylim(-0.3, GRID+0.3)
    axB.set_aspect("equal"); axB.axis("off")
    axB.set_title("(b)  Each square = 0.25% of objects", loc="left", fontsize=12)
    axB.legend(handles=class_handles(), loc="upper center",
               bbox_to_anchor=(0.5, -0.04), ncol=3)

    ss.figtitle(fig, "Figure 1 · The sample",
                "A galaxy-dominated, three-class sky survey",
                "Galaxies outnumber stars 4.6 : 1 — class imbalance is the first modelling constraint.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · n = 577,347 labelled objects.")
    savefig(fig, "fig1_composition.png")


# =========================================================================== #
#  FIGURE 2 — Redshift: the dominant but corrupted axis
# =========================================================================== #
def fig2():
    fig = plt.figure(figsize=(12.5, 6.6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0],
                           hspace=0.5, wspace=0.28,
                           left=0.10, right=0.97, top=0.68, bottom=0.11)

    # (a) RIDGELINE: three stacked density rows on a shared linear redshift axis
    axA = fig.add_subplot(gs[:, 0])
    XMAX = 6.0
    grid = np.linspace(-0.15, XMAX, 700)
    row_gap = 1.0
    peak_target = 0.82  # max height of any ridge in row-units
    rows = list(reversed(CLASS_ORDER))  # STAR bottom -> GALAXY top reads low->high z
    for k, c in enumerate(rows):
        v = df.loc[df["class"] == c, "redshift"].values
        v = v[(v > -0.15) & (v < XMAX)]
        kde = stats.gaussian_kde(v, bw_method=0.10)
        d = kde(grid)
        d = d / d.max() * peak_target
        base = k * row_gap
        axA.fill_between(grid, base, base + d, color=CLASS_COLORS[c], alpha=0.85,
                         lw=0, zorder=3 + k)
        axA.plot(grid, base + d, color="white", lw=1.4, zorder=3 + k)
        # baseline
        axA.axhline(base, color=FAINT, lw=0.8, zorder=2)
        med = np.median(df.loc[df["class"] == c, "redshift"])
        # class label: place to the RIGHT of the peak so narrow ridges (STAR) stay legible
        peak_x = grid[np.argmax(d)]
        axA.text(max(peak_x + 0.35, 0.6), base + peak_target * 0.62, c, fontsize=11,
                 fontweight="bold", color=CLASS_COLORS[c], ha="left", va="center", zorder=10)
        axA.plot([med, med], [base, base + peak_target * 0.5], color=INK, lw=1.3,
                 ls=(0, (2, 2)), zorder=9)
        axA.text(med, base + peak_target * 0.56, f"median {med:.2f}", fontsize=8,
                 color=INK, ha="center", va="bottom", zorder=10)
    axA.axvline(0, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=8)
    axA.set_ylim(-0.1, len(rows) * row_gap + 0.05)
    axA.set_xlim(-0.3, XMAX)
    axA.set_yticks([])
    axA.set_xlabel("Redshift  z")
    axA.grid(False)
    axA.set_title("(a)  Each class occupies a distinct redshift regime", loc="left", fontsize=12)

    # (b) the negative-redshift anomaly (physically impossible)
    axB = fig.add_subplot(gs[0, 1])
    neg = df[df.redshift < 0]
    nb = neg["class"].value_counts().reindex(CLASS_ORDER).fillna(0)
    axB.bar(range(3), nb.values, color=[CLASS_COLORS[c] for c in CLASS_ORDER],
            edgecolor="white", lw=1.2, width=0.66)
    axB.set_xticks(range(3)); axB.set_xticklabels(CLASS_ORDER, fontsize=9)
    axB.set_ylabel("count")
    axB.set_ylim(0, nb.max() * 1.35)
    axB.set_title(f"(b)  Negative z  ({(df.redshift<0).mean()*100:.1f}% of all rows)",
                  loc="left", fontsize=11)
    axB.text(0.04, 0.95, "physically impossible\n— a synthetic-noise tell",
             transform=axB.transAxes, ha="left", va="top",
             fontsize=8.5, color=SUBINK, style="italic")

    # (c) purity of low-z region — debunking "z≈0 ⇒ STAR"
    axC = fig.add_subplot(gs[1, 1])
    thrs = [0.001, 0.0025, 0.005, 0.01, 0.02]
    star_pur, qso_con, gal_con = [], [], []
    for t in thrs:
        sub = df[df.redshift < t]["class"].value_counts(normalize=True)
        star_pur.append(sub.get("STAR", 0)*100)
        qso_con.append(sub.get("QSO", 0)*100)
        gal_con.append(sub.get("GALAXY", 0)*100)
    x = np.arange(len(thrs))
    axC.plot(x, star_pur, "-o", color=CLASS_COLORS["STAR"], lw=2, ms=5, label="STAR")
    axC.plot(x, qso_con, "-o", color=CLASS_COLORS["QSO"], lw=2, ms=5, label="QSO")
    axC.plot(x, gal_con, "-o", color=CLASS_COLORS["GALAXY"], lw=2, ms=5, label="GALAXY")
    axC.set_xticks(x); axC.set_xticklabels([f"<{t}" for t in thrs], fontsize=8, rotation=0)
    axC.set_ylabel("% of objects")
    axC.set_xlabel("redshift threshold")
    axC.set_ylim(0, 75)
    axC.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    axC.set_title("(c)  Even at z≈0, stars are a minority", loc="left", fontsize=11)

    ss.figtitle(fig, "Figure 2 · Redshift",
                "The strongest single feature — and a deliberately noisy one",
                "Redshift carries the most information (MI = 0.52 nats) yet its physics has been corrupted: negative\nvalues exist and the classic 'zero redshift means star' rule fails.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · Gaussian-KDE ridgelines, height-normalised per class.")
    savefig(fig, "fig2_redshift.png")


# =========================================================================== #
#  FIGURE 3 — Colour space: photometric physics
# =========================================================================== #
def fig3():
    s = subsample(df, 40000)
    fig = plt.figure(figsize=(12.5, 6.6))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1], width_ratios=[1.2, 1, 1],
                           hspace=0.42, wspace=0.32,
                           left=0.07, right=0.97, top=0.68, bottom=0.1)

    # (a) the canonical colour-colour diagram (u-g vs g-r)
    axA = fig.add_subplot(gs[:, 0])
    for c in CLASS_ORDER:
        d = s[s["class"] == c]
        axA.scatter(d["u-g"], d["g-r"], s=5, alpha=0.18,
                    color=CLASS_COLORS[c], edgecolors="none", rasterized=True)
    # class centroids
    for c in CLASS_ORDER:
        d = df[df["class"] == c]
        axA.scatter(d["u-g"].median(), d["g-r"].median(), s=240, marker="X",
                    color=CLASS_COLORS[c], edgecolors=INK, linewidths=1.4, zorder=5)
    axA.set_xlim(-1, 4); axA.set_ylim(-1, 3)
    axA.set_xlabel("u − g  colour"); axA.set_ylabel("g − r  colour")
    axA.set_title("(a)  The colour–colour diagram", loc="left", fontsize=12)
    axA.legend(handles=class_handles(), loc="lower right")
    axA.text(0.02, 0.97, "✕ = class median", transform=axA.transAxes,
             va="top", fontsize=8.5, color=SUBINK)

    # (b-e) per-colour violin separations
    for k, col in enumerate(COLORS):
        ax = fig.add_subplot(gs[k // 2, 1 + k % 2])
        parts = []
        data = [df.loc[df["class"] == c, col].clip(*np.percentile(df[col], [0.5, 99.5])) for c in CLASS_ORDER]
        vp = ax.violinplot(data, showextrema=False, widths=0.85)
        for body, c in zip(vp["bodies"], CLASS_ORDER):
            body.set_facecolor(CLASS_COLORS[c]); body.set_alpha(0.7); body.set_edgecolor("white")
        # median ticks
        for i, c in enumerate(CLASS_ORDER):
            m = df.loc[df["class"] == c, col].median()
            ax.plot([i+1-0.18, i+1+0.18], [m, m], color=INK, lw=1.6, zorder=5)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(CLASS_ORDER, fontsize=8)
        ax.set_title(f"({chr(98+k)})  {col}", loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)

    ss.figtitle(fig, "Figure 3 · Colour",
                "Colours, not brightness, draw the dividing lines",
                "Differences between adjacent photometric bands (colour indices) separate the classes far better\nthan any single magnitude — g−r alone outranks every raw band in mutual information.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · 40,000-object subsample (panel a), full data (b–e).")
    savefig(fig, "fig3_colour.png")


# =========================================================================== #
#  FIGURE 4 — The cosmic distance ladder recovered (Hubble panels)
# =========================================================================== #
def fig4():
    fig = plt.figure(figsize=(12.5, 5.6))
    gs = gridspec.GridSpec(1, 3, wspace=0.12, left=0.06, right=0.95, top=0.66, bottom=0.24)
    s = subsample(df, 60000)
    zmax = {"GALAXY": 3.0, "QSO": 5.5, "STAR": 0.5}
    for k, c in enumerate(CLASS_ORDER):
        ax = fig.add_subplot(gs[k])
        d = s[s["class"] == c]
        hb = ax.hexbin(d["redshift"], d["r"], gridsize=42, cmap="stellar_seq",
                       mincnt=1, bins="log", extent=(-0.05, zmax[c], 12.5, 23.5))
        # running median trend
        dd = df[(df["class"] == c) & (df.redshift.between(0, zmax[c]))]
        if len(dd) > 500:
            qs = pd.qcut(dd["redshift"].rank(method="first"), 14, duplicates="drop")
            tr = dd.groupby(qs, observed=True).agg(z=("redshift", "median"), r=("r", "median"))
            ax.plot(tr["z"], tr["r"], color=CLASS_COLORS[c], lw=2.6,
                    path_effects=[], zorder=6)
            ax.plot(tr["z"], tr["r"], color="white", lw=4.2, zorder=5, alpha=0.6)
            ax.plot(tr["z"], tr["r"], color=CLASS_COLORS[c], lw=2.6, zorder=7)
        ax.set_xlim(-0.05, zmax[c]); ax.set_ylim(23.5, 12.5)  # mag axis inverted (brighter up)
        ax.set_xlabel("redshift  z")
        if k == 0:
            ax.set_ylabel("apparent r-band magnitude\n(brighter →)")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(c, loc="left", color=CLASS_COLORS[c], fontsize=13, fontweight="bold")
        ax.grid(alpha=0.18)

    # interpretive captions under each panel
    caps = ["distant galaxies fade:\nthe Hubble relation, recovered",
            "luminous and nearly flat:\nstandard-candle-like AGN",
            "redshift is noise here:\nno distance information"]
    panel_centres = [0.06 + (0.95 - 0.06) * (k + 0.5) / 3 for k in range(3)]
    for cx, cap in zip(panel_centres, caps):
        fig.text(cx, 0.045, cap, ha="center", va="bottom",
                 fontsize=8.8, color=SUBINK, style="italic")

    ss.figtitle(fig, "Figure 4 · Cosmology",
                "Three classes, three distance signatures",
                "Binning brightness against redshift reproduces real astrophysics: galaxies dim with distance,\nquasars stay luminous across cosmic time, and for stars the redshift axis carries no signal.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · log-density hexbins, 60k subsample; line = running median.")
    savefig(fig, "fig4_hubble.png")


# =========================================================================== #
#  FIGURE 5 — Sky cartography (spatial structure)
# =========================================================================== #
def fig5():
    fig = plt.figure(figsize=(12.5, 6.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.35, 1.0], hspace=0.4,
                           left=0.07, right=0.93, top=0.7, bottom=0.09)

    # (a) all-sky density of objects (where the survey looked)
    axA = fig.add_subplot(gs[0])
    hb = axA.hexbin(df["alpha"], df["delta"], gridsize=(60, 26), cmap="stellar_seq",
                    bins="log", mincnt=1)
    axA.set_xlim(0, 360); axA.set_ylim(-25, 82)
    axA.set_xlabel("Right ascension  α  (deg)"); axA.set_ylabel("Declination  δ  (deg)")
    axA.set_title("(a)  Survey footprint — object density on the sky", loc="left", fontsize=12)
    cb = fig.colorbar(hb, ax=axA, pad=0.01, fraction=0.025)
    cb.set_label("objects (log)", fontsize=9); cb.ax.tick_params(labelsize=8)

    # (b) QSO fraction map — spatial structure of the rarest interesting class
    axB = fig.add_subplot(gs[1])
    nb = 36
    ra_edges = np.linspace(0, 360, nb+1); dec_edges = np.linspace(-25, 82, 16)
    df["_isq"] = (df["class"] == "QSO").astype(float)
    cnt, _, _ = np.histogram2d(df["alpha"], df["delta"], bins=[ra_edges, dec_edges])
    qs, _, _ = np.histogram2d(df["alpha"], df["delta"], bins=[ra_edges, dec_edges], weights=df["_isq"])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(cnt >= 30, qs / cnt, np.nan)
    pcm = axB.pcolormesh(ra_edges, dec_edges, frac.T, cmap="stellar_div",
                         vmin=0, vmax=0.45, shading="flat")
    axB.set_xlim(0, 360); axB.set_ylim(-25, 82)
    axB.set_xlabel("Right ascension  α  (deg)"); axB.set_ylabel("Declination  δ  (deg)")
    axB.set_title("(b)  Quasar fraction varies strongly across the sky", loc="left", fontsize=12)
    cb2 = fig.colorbar(pcm, ax=axB, pad=0.01, fraction=0.025)
    cb2.set_label("QSO fraction", fontsize=9); cb2.ax.tick_params(labelsize=8)
    axB.text(0.99, 1.06, f"global QSO rate = {df['_isq'].mean()*100:.1f}%",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=8.5, color=SUBINK)

    ss.figtitle(fig, "Figure 5 · Cartography",
                "Where you look changes what you find",
                "Object density traces the survey's observing footprint, and the quasar fraction swings from near-zero\nto >40% between sky regions — sky position is a genuine, non-obvious predictor.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · cells with ≥30 objects shown in panel (b).")
    savefig(fig, "fig5_sky.png")


# =========================================================================== #
#  FIGURE 6 — Information content & correlation structure
# =========================================================================== #
def fig6():
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.preprocessing import LabelEncoder
    feats_num = ["redshift"] + COLORS + BANDS + ["alpha", "delta"]
    s = subsample(df, 80000)
    y = s["class"]
    mi = mutual_info_classif(s[feats_num].values, y, random_state=0, n_neighbors=3)
    mi = pd.Series(mi, index=feats_num)
    for c in ["spectral_type", "galaxy_population"]:
        m = mutual_info_classif(LabelEncoder().fit_transform(s[c]).reshape(-1, 1),
                                y, discrete_features=True, random_state=0)[0]
        mi[c] = m
    mi = mi.sort_values()

    fig = plt.figure(figsize=(12.5, 6.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.32,
                           left=0.13, right=0.97, top=0.68, bottom=0.12)

    # (a) MI ranking
    axA = fig.add_subplot(gs[0])
    feat_kind = {**{f: "color" for f in COLORS}, **{b: "band" for b in BANDS},
                 "redshift": "redshift", "alpha": "sky", "delta": "sky",
                 "spectral_type": "categorical", "galaxy_population": "categorical"}
    kindcol = {"redshift": CLASS_COLORS["QSO"], "color": CLASS_COLORS["GALAXY"],
               "band": "#9aa0a6", "sky": ACCENT, "categorical": CLASS_COLORS["STAR"]}
    cols = [kindcol[feat_kind[f]] for f in mi.index]
    axA.barh(range(len(mi)), mi.values, color=cols, edgecolor="white", lw=0.8, height=0.72)
    axA.set_yticks(range(len(mi))); axA.set_yticklabels(mi.index, fontsize=9)
    axA.set_xlabel("Mutual information with class  (nats)")
    axA.set_title("(a)  What the features know", loc="left", fontsize=12)
    for i, v in enumerate(mi.values):
        axA.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=8, color=SUBINK)
    leg = [Patch(facecolor=kindcol[k], label=k) for k in ["redshift", "color", "band", "sky", "categorical"]]
    axA.legend(handles=leg, loc="lower right", fontsize=8.5)
    axA.set_xlim(0, mi.max()*1.18)

    # (b) correlation heatmap of physical features
    axB = fig.add_subplot(gs[1])
    cc = df[BANDS + COLORS + ["redshift"]].corr()
    mask = np.triu(np.ones_like(cc, dtype=bool), k=1)
    sns.heatmap(cc, mask=mask, cmap="stellar_div", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.6, linecolor=CANVAS, cbar_kws={"shrink": 0.7, "label": "Pearson r"},
                ax=axB, annot=False)
    axB.set_title("(b)  Photometry is highly redundant", loc="left", fontsize=12)
    axB.tick_params(labelsize=8.5)
    axB.text(0.5, -0.16, "adjacent bands correlate r > 0.95 → strong multicollinearity",
             transform=axB.transAxes, ha="center", fontsize=8.5, color=SUBINK, style="italic")

    ss.figtitle(fig, "Figure 6 · Information",
                "Redshift leads; colours and categories carry the rest",
                "A model-agnostic mutual-information ranking and the correlation structure of the photometry,\nwhich is so redundant that raw magnitudes add little beyond their colours.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · MI on 80k subsample, k-NN estimator (k=3).")
    savefig(fig, "fig6_information.png")
    return mi


# =========================================================================== #
#  FIGURE 7 — Embedding (UMAP) of the photometric + redshift manifold
# =========================================================================== #
def fig7():
    from sklearn.preprocessing import StandardScaler
    feats = COLORS + ["redshift"]
    s = subsample(df, 25000, seed=11).copy()
    X = StandardScaler().fit_transform(s[feats].values)
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="euclidean",
                            random_state=42, n_jobs=1)
        emb = reducer.fit_transform(X)
        method = "UMAP"
    except Exception as e:
        from sklearn.decomposition import PCA
        emb = PCA(n_components=2, random_state=0).fit_transform(X)
        method = "PCA"
        print("UMAP unavailable, fell back to PCA:", e)

    s["e1"], s["e2"] = emb[:, 0], emb[:, 1]
    fig = plt.figure(figsize=(12.5, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.16,
                           left=0.05, right=0.96, top=0.68, bottom=0.08)

    axA = fig.add_subplot(gs[0])
    for c in CLASS_ORDER:
        d = s[s["class"] == c]
        axA.scatter(d["e1"], d["e2"], s=7, alpha=0.5, color=CLASS_COLORS[c],
                    edgecolors="none", rasterized=True, label=c)
    axA.set_xticks([]); axA.set_yticks([])
    axA.grid(False)
    for sp in axA.spines.values():
        sp.set_visible(True); sp.set_color(FAINT)
    axA.set_title(f"(a)  {method} embedding, coloured by class", loc="left", fontsize=12)
    axA.legend(loc="upper right", markerscale=2)

    axB = fig.add_subplot(gs[1])
    from matplotlib.colors import PowerNorm
    order = np.argsort(s["redshift"].values)  # draw high-z last so they sit on top
    sc = axB.scatter(s["e1"].values[order], s["e2"].values[order], s=7, alpha=0.7,
                     c=np.clip(s["redshift"].values[order], 0, 2.5), cmap="stellar_seq",
                     norm=PowerNorm(gamma=0.6, vmin=0, vmax=2.5),
                     edgecolors="none", rasterized=True)
    axB.set_xticks([]); axB.set_yticks([]); axB.grid(False)
    for sp in axB.spines.values():
        sp.set_visible(True); sp.set_color(FAINT)
    axB.set_title("(b)  Same map, coloured by redshift", loc="left", fontsize=12)
    cb = fig.colorbar(sc, ax=axB, fraction=0.045, pad=0.02)
    cb.set_label("redshift (clipped at 2.5)", fontsize=9); cb.ax.tick_params(labelsize=8)

    ss.figtitle(fig, "Figure 7 · Manifold",
                "The classes live in distinct neighbourhoods",
                "An unsupervised 2-D embedding of colours + redshift separates the three classes almost\nby eye, and the redshift gradient (right) explains the dominant axis of variation.")
    ss.source_note(fig, f"Source: Kaggle Playground Series S6E6 · {method} on 25k subsample, 5 standardised features.")
    savefig(fig, "fig7_embedding.png")


# =========================================================================== #
#  FIGURE 8 — The synthetic fingerprint (categoricals that defy astronomy)
# =========================================================================== #
def fig8():
    fig = plt.figure(figsize=(12.5, 6.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.3,
                           left=0.09, right=0.97, top=0.66, bottom=0.13)

    # (a) stacked composition by spectral_type
    axA = fig.add_subplot(gs[0])
    order_st = ["O/B", "A/F", "G/K", "M"]
    ct = pd.crosstab(df["spectral_type"], df["class"], normalize="index").reindex(order_st)[CLASS_ORDER]
    bottom = np.zeros(len(order_st))
    for c in CLASS_ORDER:
        axA.bar(range(len(order_st)), ct[c].values*100, bottom=bottom,
                color=CLASS_COLORS[c], edgecolor="white", lw=1.0, label=c, width=0.7)
        for i, v in enumerate(ct[c].values*100):
            if v > 6:
                axA.text(i, bottom[i]+v/2, f"{v:.0f}", ha="center", va="center",
                         fontsize=8.5, color="white", fontweight="bold")
        bottom += ct[c].values*100
    axA.set_xticks(range(len(order_st))); axA.set_xticklabels(order_st, fontweight="bold")
    axA.set_ylabel("class composition  (%)"); axA.set_ylim(0, 100)
    axA.set_xlabel("spectral_type  (hottest to coolest)")
    axA.set_title("(a)  Spectral-type labels are astronomically inverted", loc="left",
                  fontsize=12, pad=24)
    axA.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False)
    axA.grid(axis="x", visible=False)
    ss.annotate(axA, (3, 88), "'M' = cool red dwarfs in reality,\nyet 95% GALAXY here",
                (1.15, 55), color=ACCENT, fontsize=8.6)

    # (b) galaxy_population split
    axB = fig.add_subplot(gs[1])
    ct2 = pd.crosstab(df["galaxy_population"], df["class"], normalize="index")[CLASS_ORDER]
    order_gp = ["Red_Sequence", "Blue_Cloud"]
    ct2 = ct2.reindex(order_gp)
    y = np.arange(len(order_gp))[::-1]
    left = np.zeros(len(order_gp))
    for c in CLASS_ORDER:
        axB.barh(y, ct2[c].values*100, left=left, color=CLASS_COLORS[c],
                 edgecolor="white", lw=1.0, label=c, height=0.55)
        for i, v in enumerate(ct2[c].values*100):
            if v > 5:
                axB.text(left[i]+v/2, y[i], f"{v:.0f}", ha="center", va="center",
                         fontsize=8.5, color="white", fontweight="bold")
        left += ct2[c].values*100
    axB.set_yticks(y); axB.set_yticklabels(order_gp, fontweight="bold")
    axB.set_xlabel("class composition  (%)"); axB.set_xlim(0, 100)
    axB.set_title("(b)  'Red_Sequence' means overwhelmingly GALAXY", loc="left", fontsize=12)
    axB.grid(axis="y", visible=False)

    ss.figtitle(fig, "Figure 8 · The synthetic fingerprint",
                "Engineered categories that defy real astrophysics",
                "These are not raw observations: 'M-type' objects (true red dwarfs) are 95% galaxies, and the\n'red-sequence / blue-cloud' tags act as strong, if physically scrambled, class priors.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · row-normalised crosstabulations.")
    savefig(fig, "fig8_categoricals.png")


# =========================================================================== #
#  FIGURE 9 — The achievable baseline and where it struggles
# =========================================================================== #
def fig9():
    """Honest out-of-fold baseline: what accuracy is reachable, and which classes
    are genuinely confusable. Turns the report's qualitative 'overlap zone' claim
    into hard, decision-relevant evidence."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score, f1_score

    cats = ["spectral_type", "galaxy_population"]
    feats = ["redshift"] + COLORS + BANDS + ["alpha", "delta"] + cats
    s = df.sample(120000, random_state=0)
    X = s[feats].copy()
    cat_idx = [feats.index(c) for c in cats]
    for c in cats:
        X[c] = OrdinalEncoder().fit_transform(X[[c]])
    y = s["class"]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                         random_state=0, categorical_features=cat_idx)
    pred = cross_val_predict(clf, X, y, cv=3, n_jobs=-1)
    cm = confusion_matrix(y, pred, labels=CLASS_ORDER)
    cmn = cm / cm.sum(1, keepdims=True) * 100
    acc = (pred == y).mean()
    bacc = balanced_accuracy_score(y, pred)
    mf1 = f1_score(y, pred, average="macro")
    recalls = np.diag(cmn)

    fig = plt.figure(figsize=(12.5, 5.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.32,
                           left=0.09, right=0.97, top=0.66, bottom=0.14)

    # (a) confusion matrix, row-normalised
    axA = fig.add_subplot(gs[0])
    im = axA.imshow(cmn, cmap="stellar_seq", vmin=0, vmax=100, aspect="equal")
    axA.set_xticks(range(3)); axA.set_xticklabels(CLASS_ORDER)
    axA.set_yticks(range(3)); axA.set_yticklabels(CLASS_ORDER)
    axA.set_xlabel("predicted class"); axA.set_ylabel("true class")
    for i in range(3):
        for j in range(3):
            v = cmn[i, j]
            axA.text(j, i, f"{v:.1f}%", ha="center", va="center",
                     fontsize=11 if i == j else 9.5,
                     fontweight="bold" if i == j else "regular",
                     color="white" if v > 45 else INK)
    axA.set_title("(a)  Out-of-fold confusion matrix", loc="left", fontsize=12)
    axA.grid(False)
    for sp in axA.spines.values():
        sp.set_visible(False)
    ss.annotate(axA, (0, 2), "stars lost to galaxies:\nthe one real failure mode",
                (0.9, 1.75), color=ACCENT, fontsize=8.6)

    # (b) per-class recall + headline scores
    axB = fig.add_subplot(gs[1])
    ypos = np.arange(3)[::-1]
    axB.barh(ypos, recalls, color=[CLASS_COLORS[c] for c in CLASS_ORDER],
             height=0.6, edgecolor="white", lw=1.2)
    axB.set_yticks(ypos); axB.set_yticklabels(CLASS_ORDER, fontweight="bold")
    axB.set_xlim(0, 105); axB.set_xlabel("per-class recall  (%)")
    for yp, c, rc in zip(ypos, CLASS_ORDER, recalls):
        axB.text(rc - 3, yp, f"{rc:.1f}%", ha="right", va="center",
                 color="white", fontweight="bold", fontsize=10)
    axB.axvline(100, color=FAINT, lw=0.8, ls=(0, (3, 3)))
    axB.set_title("(b)  Recall by class", loc="left", fontsize=12)
    axB.grid(axis="y", visible=False)
    axB.text(0.0, -0.30,
             f"Headline (3-fold OOF, fast GBDT):   accuracy {acc*100:.1f}%      "
             f"balanced acc {bacc*100:.1f}%      macro-F1 {mf1:.3f}",
             transform=axB.transAxes, ha="left", va="top", fontsize=9.5,
             color=INK, fontweight="medium",
             bbox=dict(boxstyle="round,pad=0.5", fc="#F1F6F7", ec=CLASS_COLORS["QSO"], lw=1.0))

    ss.figtitle(fig, "Figure 9 · The achievable baseline",
                "High accuracy is within reach — stars are the battleground",
                "A fast gradient-boosted baseline already reaches ~96% accuracy out of fold. The residual difficulty is\nconcentrated in one place: ~9% of stars are mistaken for galaxies, exactly the predicted overlap zone.")
    ss.source_note(fig, "Source: Kaggle Playground Series S6E6 · HistGradientBoosting, 3-fold OOF on a 120k subsample.")
    savefig(fig, "fig9_baseline.png")
    return dict(acc=acc, bacc=bacc, mf1=mf1)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8(); fig9()
    print("ALL FIGURES DONE")

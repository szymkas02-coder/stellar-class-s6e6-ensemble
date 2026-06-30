"""
feature_group_plots.py
======================
ONE publication-style figure per proposed feature GROUP (the rows of the teaching table
in the 2026-06-24 session), to PRIORITIZE the feature-eng work — NOT to decide it.

⚠️ READ THIS BEFORE TRUSTING THE VERDICTS. Each figure shows how a group separates the
classes IN ISOLATION (mostly 1D densities). That is a *prioritization* signal only — it
ranks what to try FIRST. It does NOT prove a "SKIP" group is worthless: weak-in-isolation
features can still help via INTERACTIONS, via TARGET-ENCODING of their bins/crosses, or by
DECORRELATING the blend (this project's whole thesis is blend-value ≠ solo-strength — our
weakest solo models, knn/logreg, lifted the blend the MOST). The colour "SKIP" verdict in
particular means only "redundant for GBDTs that already see raw mags at one config (rawsky
> rich)" — NOT proven useless for linear/net members or when colours are crossed+TE'd.

**The ONLY arbiter of whether a group helps is OOF-CV (the hard rule).** So the TAKE/MAYBE/
SKIP labels = "try in this order", and we STILL intend to run the FULL Deotte feature list
through CV later (a `rawsky3` batch), incl. the MAYBE/SKIP groups, before concluding anything.
This script is laptop-safe (stratified SAMPLE, plots only — no training).

Run:
    & "C:\\Users\\szymo\\anaconda3\\envs\\geo\\python.exe" eda/feature_group_plots.py
Outputs -> eda/feature_groups/*.png
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# project imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import TRAIN_CSV, MAG_COLS, CLASSES  # noqa: E402
from eda.stellar_style import (  # noqa: E402
    apply_style, figtitle as _styled_figtitle, source_note, CLASS_COLORS, CLASS_ORDER,
    INK, SUBINK, FAINT, ACCENT, CANVAS, SEQ,
)


def figtitle(fig, kicker, title, subtitle=None, **kw):
    """Local override: DROP the subtitle row. In these figures that row is reserved for the
    verdict chip (TAKE/MAYBE/SKIP) + rationale, so the two no longer collide. The dropped
    subtitle text is folded into each figure's verdict note instead."""
    _styled_figtitle(fig, kicker, title, subtitle=None, **kw)


apply_style()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_groups")
os.makedirs(OUT, exist_ok=True)

RNG = np.random.default_rng(42)
SAMPLE_N = 120_000          # plenty for densities; keeps it fast + laptop-safe
VERDICT_COLOR = {"TAKE": "#2E8B57", "MAYBE": "#C9962E", "SKIP": "#B0504F"}


# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
def load_sample() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV)
    # stratified-ish sample: take a fixed fraction per class so minorities are visible
    parts = []
    frac = min(1.0, SAMPLE_N / len(df))
    for c in CLASSES:
        sub = df[df["class"] == c]
        n = max(1, int(round(len(sub) * frac)))
        parts.append(sub.sample(n=min(n, len(sub)), random_state=42))
    out = pd.concat(parts).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return out


def class_masks(df):
    return {c: (df["class"] == c).to_numpy() for c in CLASS_ORDER}


# --------------------------------------------------------------------------- #
#  Shared plotting helpers
# --------------------------------------------------------------------------- #
def _wrap(text, width=92):
    """Soft-wrap a note onto up to two lines so it never collides with the panels."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines[:2])


def verdict_chip(fig, verdict, note, x=0.012, y=0.86):
    """The chip + its rationale, placed as the SINGLE subtitle row (no figtitle subtitle —
    they used to collide). Sits well BELOW the bold title (~0.94) so nothing overlaps.
    The note is soft-wrapped to two lines."""
    col = VERDICT_COLOR[verdict]
    fig.text(x, y, f"  {verdict}  ", ha="left", va="top", fontsize=10.5,
             fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.35", fc=col, ec="none"))
    fig.text(x + 0.072, y + 0.004, _wrap(note), ha="left", va="top",
             fontsize=9.8, color=SUBINK, linespacing=1.25)


def class_legend(fig, loc=(0.985, 0.985)):
    handles = [Line2D([0], [0], color=CLASS_COLORS[c], lw=3, label=c) for c in CLASS_ORDER]
    fig.legend(handles=handles, loc="upper right",
               bbox_to_anchor=loc, frameon=False, fontsize=10, ncol=3,
               handlelength=1.2, columnspacing=1.2)


def kde_by_class(ax, values, masks, bins=120, clip=None, log=False, xlabel=""):
    """Overlaid normalized histograms (one per class) — the separation read."""
    v = values.astype(float)
    finite = np.isfinite(v)
    if clip is not None:
        lo, hi = np.nanpercentile(v[finite], clip)
        rng = (lo, hi)
    else:
        rng = (np.nanmin(v[finite]), np.nanmax(v[finite]))
    edges = np.linspace(rng[0], rng[1], bins)
    for c in CLASS_ORDER:
        m = masks[c] & finite
        ax.hist(v[m], bins=edges, density=True, histtype="stepfilled",
                color=CLASS_COLORS[c], alpha=0.34, lw=0)
        ax.hist(v[m], bins=edges, density=True, histtype="step",
                color=CLASS_COLORS[c], lw=1.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    if log:
        ax.set_yscale("log")
    return ax


def scatter_by_class(ax, x, y, masks, xlabel, ylabel, s=4, clipx=None, clipy=None):
    order = ["GALAXY", "QSO", "STAR"]   # draw majority first so minorities sit on top
    for c in order:
        m = masks[c]
        ax.scatter(x[m], y[m], s=s, c=CLASS_COLORS[c], alpha=0.25,
                   edgecolors="none", rasterized=True)
    if clipx:
        ax.set_xlim(*np.nanpercentile(x, clipx))
    if clipy:
        ax.set_ylim(*np.nanpercentile(y, clipy))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("  wrote", os.path.relpath(path))


# --------------------------------------------------------------------------- #
#  ROW 1 — Colour pairs (we have 7/10)  -> verdict SKIP (proven net-harmful)
# --------------------------------------------------------------------------- #
def fig_colours(df, masks):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.subplots_adjust(top=0.72, bottom=0.13, left=0.06, right=0.985, wspace=0.28)
    cols = {
        "u - g": df["u"] - df["g"],
        "g - r": df["g"] - df["r"],
        "i - z": df["i"] - df["z"],
    }
    for ax, (name, val) in zip(axes, cols.items()):
        kde_by_class(ax, val.to_numpy(), masks, clip=(1, 99), xlabel=name)
    figtitle(fig, "Feature group 1 / 8",
             "Colour indices (band differences)",
             "We already use 7 of 10. Classes overlap heavily here — colours alone barely separate.")
    verdict_chip(fig, "SKIP",
                 "Our isolation already proved colour math is net-harmful: rawsky 0.96874 > rich 0.96822. "
                 "Trees reconstruct colours from raw mags.")
    class_legend(fig)
    source_note(fig, "S6E6 train sample (stratified). Density per class, 1–99th pct clipped.")
    save(fig, "01_colours.png")


# --------------------------------------------------------------------------- #
#  ROW 2 — Flux (10^(-0.4 mag)) + flux shape stats   -> MAYBE
# --------------------------------------------------------------------------- #
def fig_flux(df, masks):
    flux = {b: np.power(10.0, -0.4 * df[b].to_numpy()) for b in MAG_COLS}
    F = np.vstack([flux[b] for b in MAG_COLS]).T          # (n,5)
    flux_mean = F.mean(axis=1)
    flux_range = F.max(axis=1) - F.min(axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.subplots_adjust(top=0.72, bottom=0.13, left=0.06, right=0.985, wspace=0.28)
    kde_by_class(axes[0], flux["r"], masks, clip=(1, 98), log=True, xlabel="r-band flux  10^(-0.4 r)")
    kde_by_class(axes[1], flux_mean, masks, clip=(1, 98), log=True, xlabel="flux mean (5 bands)")
    kde_by_class(axes[2], flux_range, masks, clip=(1, 98), log=True, xlabel="flux range (max - min)")
    figtitle(fig, "Feature group 2 / 8",
             "Flux transform  10^(-0.4·mag)  + flux shape",
             "Luminosity-space remap of magnitudes. A nonlinear view trees don't get for free.")
    verdict_chip(fig, "MAYBE",
                 "Some shift between classes in flux mean/range, but it's a monotone remap of mags — "
                 "modest extra signal. Cheap; defer to the full batch.")
    class_legend(fig)
    source_note(fig, "S6E6 train sample. Log-density (flux is heavy-tailed).")
    save(fig, "02_flux.png")


# --------------------------------------------------------------------------- #
#  ROW 3 — Magnitude shape: mag_slope + curvature  -> MAYBE
# --------------------------------------------------------------------------- #
def fig_magshape(df, masks):
    M = df[MAG_COLS].to_numpy()                            # u,g,r,i,z order
    xband = np.arange(5)
    # least-squares slope of mag across the 5 bands, per row
    xm = xband - xband.mean()
    slope = (M - M.mean(axis=1, keepdims=True)) @ xm / (xm @ xm)
    curv = df["u"].to_numpy() - 2 * df["r"].to_numpy() + df["z"].to_numpy()   # u-2r+z
    magstd = M.std(axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.subplots_adjust(top=0.72, bottom=0.13, left=0.06, right=0.985, wspace=0.28)
    kde_by_class(axes[0], slope, masks, clip=(1, 99), xlabel="mag_slope (fit across u→z)")
    kde_by_class(axes[1], curv, masks, clip=(1, 99), xlabel="curvature  u − 2r + z")
    kde_by_class(axes[2], magstd, masks, clip=(1, 99), xlabel="mag std (across bands)")
    figtitle(fig, "Feature group 3 / 8",
             "Magnitude shape: slope & curvature across bands",
             "2nd-difference 'curvature' is a true nonlinearity trees approximate poorly.")
    verdict_chip(fig, "MAYBE",
                 "Curvature shows a visible STAR vs GALAXY/QSO shift. Cheap numeric adds — fold into the full batch.")
    class_legend(fig)
    source_note(fig, "S6E6 train sample. mag_slope = LS fit of magnitude vs band index.")
    save(fig, "03_mag_shape.png")


# --------------------------------------------------------------------------- #
#  ROW 4 — distmod / absolute-magnitude proxy   -> TAKE (high)
# --------------------------------------------------------------------------- #
def fig_distmod(df, masks):
    z = df["redshift"].to_numpy()
    az = np.abs(z)
    distmod = 5.0 * np.log10(np.clip(az, 1e-6, None))     # 5 log10|z|
    abs_r = df["r"].to_numpy() - distmod                  # absolute-mag proxy in r
    abs_g = df["g"].to_numpy() - distmod

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.subplots_adjust(top=0.72, bottom=0.13, left=0.06, right=0.985, wspace=0.28)
    kde_by_class(axes[0], distmod, masks, clip=(0.5, 99.5), xlabel="distmod  5·log10|z|")
    kde_by_class(axes[1], abs_r, masks, clip=(0.5, 99.5), xlabel="abs-mag proxy  r − distmod")
    scatter_by_class(axes[2], df["r"].to_numpy(), abs_r, masks,
                     xlabel="apparent r", ylabel="absolute r (r − distmod)",
                     clipx=(0.5, 99.5), clipy=(0.5, 99.5))
    figtitle(fig, "Feature group 4 / 8",
             "Absolute-magnitude proxy  (apparent mag − distance modulus)",
             "Real astronomy: combine z and mag the PHYSICALLY-correct way, not our crude z×mag.")
    verdict_chip(fig, "TAKE",
                 "Strong class structure: distmod cleanly splits STAR (z≈0) from GALAXY/QSO, and the abs-mag "
                 "proxy stratifies the three. Better than our z_x_r.")
    class_legend(fig)
    source_note(fig, "S6E6 train sample. distmod uses |z| (negatives kept, per project rule).")
    save(fig, "04_distmod.png")


# --------------------------------------------------------------------------- #
#  ROW 5 — Sky 3D unit vector (fixes the alpha wrap)   -> TAKE (high)
# --------------------------------------------------------------------------- #
def fig_sky_vector(df, masks):
    a = np.deg2rad(df["alpha"].to_numpy())
    d = np.deg2rad(df["delta"].to_numpy())
    sky_x = np.cos(d) * np.cos(a)
    sky_y = np.cos(d) * np.sin(a)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.subplots_adjust(top=0.70, bottom=0.12, left=0.06, right=0.985, wspace=0.22)

    # LEFT: raw alpha bins break the wrap — show alpha as a ring coloured by QSO fraction
    nb = 60
    abin = np.minimum((df["alpha"].to_numpy() / (360 / nb)).astype(int), nb - 1)
    is_qso = (df["class"] == "QSO").to_numpy().astype(float)
    qfrac = np.array([is_qso[abin == k].mean() if (abin == k).any() else np.nan for k in range(nb)])
    theta = np.linspace(0, 2 * np.pi, nb, endpoint=False)
    ax0 = axes[0]
    sc = ax0.scatter(np.cos(theta), np.sin(theta), c=qfrac, cmap=SEQ, s=140,
                     edgecolors=INK, linewidths=0.4, vmin=np.nanmin(qfrac), vmax=np.nanmax(qfrac))
    ax0.scatter([np.cos(0)], [np.sin(0)], s=260, facecolors="none", edgecolors=ACCENT, linewidths=1.6)
    ax0.annotate("α = 0° and α = 359°\nare NEIGHBOURS on the sky\n(opposite ends of a linear bin)",
                 xy=(1.0, 0.0), xytext=(0.15, -0.55), color=ACCENT, fontsize=9.5, ha="left",
                 arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1.0, connectionstyle="arc3,rad=0.25"))
    ax0.set_aspect("equal"); ax0.axis("off")
    ax0.set_title("Sky is a CIRCLE: QSO fraction vs RA (α)")
    cb = fig.colorbar(sc, ax=ax0, fraction=0.046, pad=0.04)
    cb.set_label("QSO fraction in α-ring", fontsize=9)

    # RIGHT: the unit-vector plane, coloured by class — continuous, no discontinuity
    scatter_by_class(axes[1], sky_x, sky_y, masks,
                     xlabel="sky_x = cos δ · cos α", ylabel="sky_y = cos δ · sin α", s=4)
    axes[1].set_aspect("equal")
    axes[1].set_title("3D unit-vector plane (sky_x, sky_y) by class")

    figtitle(fig, "Feature group 5 / 8",
             "Sky geometry done right: 3D unit vector  (sky_x, sky_y, sky_z)",
             "Our α/δ bins put α=359° and α=1° in OPPOSITE bins though they're adjacent on the sky.")
    verdict_chip(fig, "TAKE",
                 "QSO fraction varies smoothly AROUND the RA circle — the unit vector encodes that without "
                 "the wrap-around break our linear bins impose.")
    class_legend(fig)
    source_note(fig, "S6E6 train sample. Left: QSO fraction per RA ring; right: unit-vector projection.")
    save(fig, "05_sky_vector.png")


# --------------------------------------------------------------------------- #
#  ROW 6 — Artifact floor-bins, TARGET-ENCODED   -> TAKE (HIGHEST)
# --------------------------------------------------------------------------- #
def fig_artifact_bins(df, masks):
    """The headline group: synthetic-data quantization artifacts. We show that binning on
    floor() of raw values reveals class structure beyond the smooth float — i.e. there IS a
    generator grid to exploit. This is 'sky_cell, generalized'."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    fig.subplots_adjust(top=0.70, bottom=0.14, left=0.06, right=0.985, wspace=0.30)

    def bin_qso_profile(ax, binvals, label, maxbins=80):
        vals, inv = np.unique(binvals, return_inverse=True)
        is_qso = (df["class"] == "QSO").to_numpy().astype(float)
        is_star = (df["class"] == "STAR").to_numpy().astype(float)
        qf = np.array([is_qso[inv == k].mean() for k in range(len(vals))])
        sf = np.array([is_star[inv == k].mean() for k in range(len(vals))])
        cnt = np.array([(inv == k).sum() for k in range(len(vals))])
        keep = cnt >= 30
        if keep.sum() > maxbins:
            idx = np.argsort(vals[keep])
            sel = np.where(keep)[0][idx]
        else:
            sel = np.where(keep)[0]
        x = vals[sel]
        ax.plot(x, qf[sel], color=CLASS_COLORS["QSO"], lw=1.8, marker="o", ms=2.5, label="QSO")
        ax.plot(x, sf[sel], color=CLASS_COLORS["STAR"], lw=1.8, marker="o", ms=2.5, label="STAR")
        ax.axhline((df["class"] == "QSO").mean(), color=CLASS_COLORS["QSO"], ls=":", lw=1, alpha=0.7)
        ax.axhline((df["class"] == "STAR").mean(), color=CLASS_COLORS["STAR"], ls=":", lw=1, alpha=0.7)
        ax.set_xlabel(label)
        ax.set_ylabel("class fraction in bin")

    bin_qso_profile(axes[0], np.floor(df["alpha"].to_numpy()).astype(int), "floor(alpha)  (1° artifact bins)")
    bin_qso_profile(axes[1], np.floor(df["redshift"].to_numpy() * 10).astype(int), "floor(redshift × 10)")
    ug = (df["u"] - df["g"]).to_numpy()
    bin_qso_profile(axes[2], np.floor(ug * 2).astype(int), "floor((u−g) × 2)")

    axes[0].legend(loc="upper right", fontsize=9, frameon=False)
    figtitle(fig, "Feature group 6 / 8  * headline",
             "Artifact floor-bins → target-encoded  (the synthetic-data exploit)",
             "Dotted = global class prior. Where the lines depart the prior, a generator grid carries signal.")
    verdict_chip(fig, "TAKE",
                 "HIGHEST priority — this is our proven 'sky-cell TE is the signal' finding, generalized. "
                 "Bins of floor(raw) swing far from the prior -> exploitable quantization.")
    source_note(fig, "S6E6 train sample. Per-bin QSO/STAR fraction (bins with ≥30 rows).")
    save(fig, "06_artifact_bins.png")


# --------------------------------------------------------------------------- #
#  ROW 7 — Calculated categoricals (reconstruct generator labels)  -> TAKE
# --------------------------------------------------------------------------- #
def fig_calc_cats(df, masks):
    """Show that the synthetic cat labels are RECONSTRUCTIBLE from magnitudes: colour space
    cleanly maps onto spectral_type / galaxy_population. If a formula made them, we can rebuild them."""
    gr = (df["g"] - df["r"]).to_numpy()
    ur = (df["u"] - df["r"]).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.subplots_adjust(top=0.70, bottom=0.12, left=0.06, right=0.985, wspace=0.24)

    # colour vs the synthetic spectral_type -> if reconstructible, boxes separate
    st = df["spectral_type"].astype(str)
    cats = sorted(st.unique())
    data = [gr[(st == c).to_numpy()] for c in cats]
    lo, hi = np.nanpercentile(gr, [1, 99])
    bp = axes[0].boxplot(data, vert=True, patch_artist=True, widths=0.6, showfliers=False,
                         medianprops=dict(color=INK, lw=1.4))
    for patch in bp["boxes"]:
        patch.set_facecolor(CLASS_COLORS["GALAXY"]); patch.set_alpha(0.55); patch.set_edgecolor(INK)
    axes[0].set_xticklabels(cats, rotation=0)
    axes[0].set_ylim(lo, hi)
    axes[0].set_xlabel("synthetic spectral_type"); axes[0].set_ylabel("g − r colour")
    axes[0].set_title("spectral_type is a function of colour\n(so spectral_type_calc is reconstructible)")

    pop = df["galaxy_population"].astype(str)
    pcats = sorted(pop.unique())
    pdata = [ur[(pop == c).to_numpy()] for c in pcats]
    plo, phi = np.nanpercentile(ur, [1, 99])
    bp2 = axes[1].boxplot(pdata, vert=True, patch_artist=True, widths=0.5, showfliers=False,
                          medianprops=dict(color=INK, lw=1.4))
    for patch in bp2["boxes"]:
        patch.set_facecolor(CLASS_COLORS["QSO"]); patch.set_alpha(0.5); patch.set_edgecolor(INK)
    axes[1].set_xticklabels(pcats, rotation=0)
    axes[1].set_ylim(plo, phi)
    axes[1].set_xlabel("synthetic galaxy_population"); axes[1].set_ylabel("u − r colour")
    axes[1].set_title("galaxy_population is a function of colour\n(so galaxy_population_calc is reconstructible)")

    figtitle(fig, "Feature group 7 / 8",
             "Calculated categoricals: re-derive the generator's labels from magnitudes",
             "The synthetic cats were COMPUTED from a formula — so a model can rebuild & cross them.")
    verdict_chip(fig, "TAKE",
                 "Clear monotone mapping colour→label -> spectral_calc / pop_calc are reconstructible. "
                 "Crossing calc×given cats is a synthetic-data exploit. Full batch.")
    source_note(fig, "S6E6 train sample. Boxplots: colour distribution within each synthetic label.")
    save(fig, "07_calc_cats.png")


# --------------------------------------------------------------------------- #
#  ROW 8 — Quantile-bin crosses, target-encoded  -> MAYBE/TAKE
# --------------------------------------------------------------------------- #
def fig_quantile_cross(df, masks):
    """Show a 2D target-encode-able structure: bin alpha & delta into quantiles, the CROSS
    cell's QSO fraction varies a lot — exactly what the sky_cell TE already exploits, here as
    a generic q-bin cross we can replicate on any pair (colour×colour, z×mag, ...)."""
    nq = 24
    aq = pd.qcut(df["alpha"], nq, labels=False, duplicates="drop").to_numpy()
    dq = pd.qcut(df["delta"], nq, labels=False, duplicates="drop").to_numpy()
    is_qso = (df["class"] == "QSO").to_numpy().astype(float)
    na, nd = aq.max() + 1, dq.max() + 1
    grid = np.full((nd, na), np.nan)
    for ia in range(na):
        for idd in range(nd):
            m = (aq == ia) & (dq == idd)
            if m.sum() >= 20:
                grid[idd, ia] = is_qso[m].mean()

    fig, ax = plt.subplots(figsize=(9.2, 7.4))
    fig.subplots_adjust(top=0.74, bottom=0.10, left=0.09, right=0.99)
    im = ax.imshow(grid, cmap=SEQ, aspect="auto", origin="lower",
                   vmin=np.nanpercentile(grid, 2), vmax=np.nanpercentile(grid, 98))
    ax.set_xlabel("alpha quantile bin (q=24)")
    ax.set_ylabel("delta quantile bin (q=24)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("QSO fraction in cell")
    figtitle(fig, "Feature group 8 / 8",
             "Quantile-bin CROSSES → target-encoded",
             "Each cell is a crossed q-bin category; its QSO fraction is the target-encode value.")
    verdict_chip(fig, "TAKE",
                 "Strong cell-to-cell QSO swings (light↔dark) = lots of target-encodable structure. This is the "
                 "generic version of the sky_cell TE; replicate on colour×colour, z×mag too.",
                 x=0.09, y=0.86)
    source_note(fig, "S6E6 train sample. alpha×delta quantile cross; cells with ≥20 rows.")
    save(fig, "08_quantile_cross.png")


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #
def main():
    print("loading sample ...")
    df = load_sample()
    bal = ", ".join("{}:{:.0%}".format(c, (df["class"] == c).mean()) for c in CLASS_ORDER)
    print("  sample = {:,} rows  ({})".format(len(df), bal))
    masks = class_masks(df)
    print("rendering figures -> eda/feature_groups/")
    fig_colours(df, masks)
    fig_flux(df, masks)
    fig_magshape(df, masks)
    fig_distmod(df, masks)
    fig_sky_vector(df, masks)
    fig_artifact_bins(df, masks)
    fig_calc_cats(df, masks)
    fig_quantile_cross(df, masks)
    print("done.")


if __name__ == "__main__":
    main()

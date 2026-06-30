"""
stellar_style.py
================
A self-contained publication design system for the Stellar Classification EDA.

The aesthetic targets the visual language of high-end scientific communication
(Nature / Science figures, IPCC assessment graphics): restrained ink, generous
whitespace, a disciplined categorical palette, perceptually-uniform sequential
ramps, and typographic hierarchy. Import `apply_style()` once at the top of a
notebook/script to register everything.
"""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from cycler import cycler

# --------------------------------------------------------------------------- #
#  Palette
# --------------------------------------------------------------------------- #
# Three classes, three physically-evocative hues:
#   GALAXY -> warm amber (extended, dusty systems)
#   QSO    -> electric cyan (luminous, blue, distant accretion engines)
#   STAR   -> deep magenta/rose (point sources, our own galaxy's denizens)
# Chosen to remain distinguishable under the most common forms of colour-blindness
# and to read clearly on the off-white canvas.
CLASS_COLORS = {
    "GALAXY": "#E8A33D",   # amber
    "QSO":    "#1FB6C1",   # cyan
    "STAR":   "#C5417B",   # rose
}
CLASS_ORDER = ["GALAXY", "QSO", "STAR"]

# Editorial neutrals
INK        = "#1A1A22"   # near-black for primary text / strong lines
SUBINK     = "#5B5B66"   # secondary text
FAINT      = "#B9B9C2"   # gridlines, axis spines
CANVAS     = "#FBFAF7"   # warm off-white page
PANEL      = "#FFFFFF"   # plotting panel
ACCENT     = "#3C6E9C"   # cool slate accent for annotations / fits

# Sequential ramp (perceptually smooth, "deep space" -> "ignition")
SEQ = LinearSegmentedColormap.from_list(
    "stellar_seq",
    ["#0B132B", "#1C3A5E", "#3C6E9C", "#5BB8C4", "#E8C547", "#F4E8C1"],
)
# Diverging ramp for correlation matrices, centred on the canvas tone
DIV = LinearSegmentedColormap.from_list(
    "stellar_div",
    ["#1FB6C1", "#9ED9DD", CANVAS, "#EBC08A", "#C5417B"],
)

mpl.colormaps.register(SEQ, force=True)
mpl.colormaps.register(DIV, force=True)


def apply_style():
    """Register the full rcParams design system."""
    plt.rcParams.update({
        # ---- canvas ----
        "figure.facecolor":  CANVAS,
        "axes.facecolor":    PANEL,
        "savefig.facecolor": CANVAS,
        "figure.dpi":        120,
        "savefig.dpi":       200,
        "savefig.bbox":      "tight",

        # ---- typography ----
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
        "font.size":         11,
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "axes.titlepad":     10,
        "axes.labelsize":    11,
        "axes.labelcolor":   INK,
        "axes.labelweight":  "regular",
        "xtick.labelsize":   9.5,
        "ytick.labelsize":   9.5,
        "legend.fontsize":   10,

        # ---- ink ----
        "text.color":        INK,
        "axes.edgecolor":    FAINT,
        "axes.linewidth":    1.0,
        "xtick.color":       SUBINK,
        "ytick.color":       SUBINK,
        "xtick.major.size":  4,
        "ytick.major.size":  4,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,

        # ---- spines: keep only left + bottom (editorial minimalism) ----
        "axes.spines.top":   False,
        "axes.spines.right": False,

        # ---- grid ----
        "axes.grid":         True,
        "axes.axisbelow":    True,
        "grid.color":        FAINT,
        "grid.alpha":        0.35,
        "grid.linewidth":    0.8,

        # ---- legend ----
        "legend.frameon":    False,
        "legend.handlelength": 1.4,

        # ---- default colour cycle ----
        "axes.prop_cycle":   cycler(color=list(CLASS_COLORS.values())),

        "figure.constrained_layout.use": False,
    })


# --------------------------------------------------------------------------- #
#  Annotation helpers — consistent figure furniture across the report
# --------------------------------------------------------------------------- #
def figtitle(fig, kicker, title, subtitle=None, x=0.012, y=0.985):
    """IPCC/Nature-style stacked header: small kicker, bold title, grey subtitle."""
    # widen the kicker with hair-spaces for an editorial, tracked-out look
    tracked = " ".join(list(kicker.upper()))
    fig.text(x, y, tracked, ha="left", va="top",
             fontsize=9.5, fontweight="bold", color=CLASS_COLORS["QSO"])
    fig.text(x, y - 0.045, title, ha="left", va="top",
             fontsize=17, fontweight="bold", color=INK)
    if subtitle:
        fig.text(x, y - 0.092, subtitle, ha="left", va="top",
                 fontsize=10.5, color=SUBINK)


def source_note(fig, text, x=0.012, y=0.012):
    """Footer source/credit line, IPCC report convention."""
    fig.text(x, y, text, ha="left", va="bottom", fontsize=8, color=FAINT)


def annotate(ax, xy, text, xytext, color=ACCENT, fontsize=9.5, **kw):
    """Lightweight callout with a thin elbow connector."""
    ax.annotate(
        text, xy=xy, xytext=xytext, fontsize=fontsize, color=color,
        fontweight="medium", ha=kw.pop("ha", "left"), va=kw.pop("va", "center"),
        arrowprops=dict(arrowstyle="-", color=color, lw=1.0,
                        connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.3", fc=to_rgba(CANVAS, 0.9),
                  ec=to_rgba(color, 0.4), lw=0.8),
        **kw,
    )


def declutter(ax):
    """Tidy a single axis to the house minimal style."""
    ax.tick_params(length=4, width=1.0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return ax

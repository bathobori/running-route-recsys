"""Figure palette and layout helpers.

Every figure in every direction uses these, so a reader can put two directions side by
side and trust that a colour means the same thing in both.

Two categorical colours only: S1 (blue) is the default, S2 (orange) marks the one element
a figure is about. Titles say what is plotted, never the conclusion.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from common.paths import FIGURES, RESULTS

# Validated palette: chart chrome plus two categorical slots.
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
S1, S2 = "#2a78d6", "#eb6834"
DIM = "#c9d7ea"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUES = LinearSegmentedColormap.from_list("blues", RAMP)


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.frameon": False,
    })


def finish(ax, title, subtitle=None, xlabel=None, ylabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_title(title, color=INK, fontsize=13.5, fontweight="semibold",
                 loc="left", pad=30 if subtitle else 12)
    if subtitle:
        # offset in points, not axes fraction, so it clears the title at any figure size
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 8), textcoords="offset points",
                    color=INK_2, fontsize=10.5, va="bottom", ha="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10.5, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5, labelpad=8)


def save(fig, name):
    """Write to results/figures/. The letter prefix of `name` says which direction."""
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, name), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {os.path.relpath(os.path.join(FIGURES, name), os.path.dirname(RESULTS))}")

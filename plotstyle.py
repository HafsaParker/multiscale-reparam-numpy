"""Shared figure styling: larger fonts, thicker lines, colour-blind-safe palette.

The palette is the Okabe-Ito set, which is distinguishable under the common forms
of colour-blindness. Import apply() at the top of any plotting script.
"""
import matplotlib as mpl

# Okabe-Ito, colour-blind safe
PALETTE = {"plain": "#0072B2", "fixed": "#009E73", "rsf": "#E69F00"}
NAMES = {"plain": "Plain 5x5", "fixed": "Fixed-mix", "rsf": "RSF"}


def apply():
    mpl.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 13,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "axes.linewidth": 1.0,
        "grid.alpha": 0.3,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })

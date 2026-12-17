"""Shared matplotlib style for all figures (light background, thin marks, recessive grid)."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

INK = "#191919"        # primary text
INK2 = "#666666"       # secondary text: ticks, legends, axis titles
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MINT = "#1fa07a"       # series 1 (mint green, dark enough for thin lines on white)
PINK = "#e0528e"       # series 2 (pink)
GOOD = "#006c10"       # "correct" label text
BAD = "#dc3c3d"        # "incorrect" label text

# Single-hue sequential ramp (white -> dark mint) for the confusion matrix.
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "mint_seq", ["#ffffff", "#d6f5ea", "#a0e6cc", "#5fcfa6", "#2bb085", "#16865f", "#0b5c41"])


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
        "font.size": 9,
    })

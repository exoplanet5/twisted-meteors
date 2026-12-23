"""Shared figure style (light surface) and colours by entity."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID, SURF = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
C = {"atmosphere": BLUE, "camera": ORANGE, "measured": INK}          # colour follows the entity everywhere
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10.5,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False, "text.color": INK, "savefig.dpi": 160})

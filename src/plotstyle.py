"""Estilo visual sóbrio e consistente para todas as figuras."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .config import C_DARK, C_GRID, C_MUTED, SEQ_CMAP  # noqa: E402

SEQ = LinearSegmentedColormap.from_list("seq_blue", SEQ_CMAP)


def apply():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": C_GRID,
        "axes.labelcolor": C_MUTED,
        "axes.titlecolor": C_DARK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": C_GRID,
        "grid.linewidth": 0.8,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": C_DARK,
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  figura: {path.name}")

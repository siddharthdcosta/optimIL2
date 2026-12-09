"""The figure style of figures/STYLE.md as code. Call apply_theme() before plotting."""
import colorsys
from pathlib import Path

import matplotlib
from matplotlib.colors import to_hex, to_rgb

INK = "#2B2B2B"
TEAL = "#3CAFB9"
ORANGE = "#F5870F"
GRAY_DARK, GRAY, GRAY_LIGHT = "#4A4A4A", "#999999", "#E0E0E0"
FILL_ALPHA = 0.27
PANEL = (2.8, 2.2)  # inches, one panel

LABEL, TICK, VALUE, LEGEND, LETTER = 7, 6, 6.5, 5.5, 8  # font sizes in points


def desaturate(color: str, amount: float = 0.4) -> str:
    """The colour with its saturation lowered by `amount` (0 to 1)."""
    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    return to_hex(colorsys.hls_to_rgb(h, l, s * (1 - amount)))


def blend(color: str, share: float, base: str = "#FFFFFF") -> str:
    """`base` mixed towards `color`: 0 gives base, 1 gives color. Steps of a sequential ramp."""
    a, b = to_rgb(base), to_rgb(color)
    return to_hex([x + (y - x) * share for x, y in zip(a, b)])


TEAL_SOFT = desaturate(TEAL)
ORANGE_SOFT = desaturate(ORANGE)


def apply_theme() -> None:
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": TICK,
        "axes.labelsize": LABEL, "axes.titlesize": LABEL,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "legend.fontsize": LEGEND, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.5, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def full_box(ax) -> None:
    """Draw all four spines: for heatmaps, stacked bars and precision-recall plots."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)


def panel_letter(ax, letter: str, x: float = -0.22) -> None:
    ax.text(x, 1.04, letter.lower(), transform=ax.transAxes, fontsize=LETTER, fontweight="bold", va="bottom", ha="left")


def save(fig, path: Path, transparent: bool = False) -> Path:
    """Write the figure in the style's format. The suffix of `path` picks PDF or PNG.

    `transparent` leaves the background clear instead of white, for slides and posters.
    """
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.05, transparent=transparent)
    return path

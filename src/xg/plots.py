"""Shared plotting style and pitch helpers (matplotlib + mplsoccer)."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from xg.config import FIGURES_DIR

# Validated categorical order (CVD-safe adjacent pairs) + recessive chrome.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, GREY, LIGHT_GREY = "#ec4647", "#9c9c9c", "#e6e6e6"
TEXT, TEXT_2 = "#191919", "#666666"
SERIES = [BLUE, ORANGE, AQUA]

# Sequential: one hue (blue), light -> dark.
BLUES = LinearSegmentedColormap.from_list(
    "xg_blues", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)
# Diverging: blue <-> red with a neutral grey midpoint.
DIVERGING = LinearSegmentedColormap.from_list("xg_div", [RED, "#efefef", BLUE])
CATEGORICAL = ListedColormap(SERIES)


def set_style() -> None:
    """Thin marks, hairline grid, readable text inks."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": LIGHT_GREY,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#efefef",
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "font.family": "sans-serif",
            "axes.prop_cycle": mpl.cycler(color=SERIES),
        }
    )


def half_pitch(ax=None, figsize=(6, 5)):
    """A vertical StatsBomb half pitch (attacking upwards)."""
    from mplsoccer import VerticalPitch

    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pad_bottom=-10,
        line_color="#c8c8c8",
        line_zorder=2,
        linewidth=1,
    )
    if ax is None:
        fig, ax = pitch.draw(figsize=figsize)
    else:
        pitch.draw(ax=ax)
        fig = ax.figure
    return pitch, fig, ax


def save(fig: plt.Figure, name: str, folder: Path = FIGURES_DIR) -> Path:
    """Save a figure as PNG under ``reports/figures`` and close it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path

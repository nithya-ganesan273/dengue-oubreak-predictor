"""
Shared plot styling so every figure in the repo and the dashboard looks like it
came from the same project.

Kept deliberately small: one colour list, one rcParams call, one save helper that
guarantees a consistent DPI and closes the figure (matplotlib figures left open
in a Streamlit rerun loop leak memory).
"""

from __future__ import annotations

from pathlib import Path

from matplotlib import pyplot as plt

# Colour-blind-safe qualitative palette (Okabe-Ito derived), ordered so the
# first two are the most distinguishable pair. Eight entries because the
# dashboard plots the top eight states as one series each - with seven, Plotly
# recycles the first colour and two states become indistinguishable.
PALETTE = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # purple-pink
    "#E69F00",  # orange
    "#56B4E9",  # sky
    "#8C564B",  # brown
    "#332288",  # indigo
)

RISK_COLOURS = {"high": "#D55E00", "medium": "#E69F00", "low": "#009E73"}

DPI = 150


def style() -> None:
    """Apply the project's matplotlib defaults. Safe to call repeatedly."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E5E5E5",
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4D4D4D",
            "axes.labelcolor": "#1A1A1A",
            "axes.titlesize": 12,
            "axes.titleweight": "600",
            "axes.labelsize": 10,
            "xtick.color": "#4D4D4D",
            "ytick.color": "#4D4D4D",
            "font.size": 10,
            "legend.frameon": False,
        }
    )


def save(figure, path: Path) -> None:
    """Write a figure at project DPI and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)

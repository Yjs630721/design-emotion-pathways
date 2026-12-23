"""Repository-wide plotting palette and Matplotlib defaults.

Palette semantics (fixed across every figure):
    sensory-aesthetic elements  -> blue
    meaning-narrative elements  -> orange
    quantities with no group    -> purple accent
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PT = 1 / 72

COLORS = {"sensory": "#1F6FB2", "narrative": "#C2551B", "accent": "#6E5A96"}

SANS = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]


def _first_available(names: list[str]) -> str:
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in installed), "DejaVu Sans")


def apply_style() -> None:
    """Apply one sans-serif typeface and size, clean axes, and lines of at least one point."""
    face = _first_available(SANS)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [face],
            "mathtext.fontset": "custom",
            "mathtext.rm": face,
            "mathtext.it": f"{face}:italic",
            "mathtext.bf": f"{face}:bold",
            "mathtext.cal": face,
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.linewidth": 1.0,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )

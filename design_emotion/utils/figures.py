"""Figure builders used by the ``scripts/plot_*.py`` entry points."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from design_emotion.constructs import NARRATIVE, OUTCOME_NAMES, OUTCOMES, SENSORY
from design_emotion.utils.style import COLORS, PT, apply_style

LABELS = {SENSORY: "Sensory\u2013aesthetic", NARRATIVE: "Meaning\u2013narrative"}


def group_effects_figure(group_means: pd.DataFrame, path: str | Path) -> None:
    """Group means of the indirect (panel a) and direct (panel b) effects across the ordered outcomes.

    Both panels are written to one file at print width, with panel letters above the legends.
    """
    apply_style()
    gm = group_means.set_index("outcome").loc[list(OUTCOMES)]
    width, height, panel = 372.0, 160.0, 182.28
    fig = plt.figure(figsize=(width * PT, height * PT))
    panels = (("indirect", "Indirect effect, $a$ \u00d7 $b$", NARRATIVE), ("direct", "Direct effect, $c$\u2032", SENSORY))
    x = range(len(OUTCOMES))
    for k, (kind, ylabel, emph) in enumerate(panels):
        x0 = k * (width - panel)
        ax = fig.add_axes([(x0 + 32) / width, 19 / height, 143 / width, 113 / height])
        for g, marker in ((SENSORY, "o"), (NARRATIVE, "s")):
            strong = g == emph
            ax.plot(x, gm[f"{kind}_{g}"], marker=marker, ms=4.6 if strong else 4, lw=2.0 if strong else 1.2, color=COLORS[g], label=LABELS[g], clip_on=False)
        ax.set_xticks(list(x), [OUTCOME_NAMES[o] for o in OUTCOMES])
        ax.set_xlim(-0.3, len(OUTCOMES) - 0.66)
        vals = gm[[f"{kind}_{SENSORY}", f"{kind}_{NARRATIVE}"]].to_numpy()
        ax.set_ylim(min(0.0, float(vals.min())), float(vals.max()) * 1.18)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
        ax.set_ylabel(ylabel, labelpad=3)
        fig.text((x0 + 1) / width, (height - 8) / height, "ab"[k], weight="bold", va="baseline")
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="upper center",
            bbox_to_anchor=((x0 + panel / 2) / width, (height - 9) / height),
            ncol=2,
            handlelength=1.8,
            columnspacing=1.2,
            handletextpad=0.5,
            borderpad=0.2,
        )
    fig.savefig(path)
    plt.close(fig)


def destinations_figure(counts: pd.DataFrame, path: str | Path) -> None:
    """Number of sampled destinations per provincial-level unit."""
    apply_style()
    counts = counts.sort_values("n")
    fig, ax = plt.subplots(figsize=(372 * PT, 169 * PT), layout="constrained")
    ax.barh(counts["province"], counts["n"], color=COLORS["accent"], height=0.62)
    for y, v in enumerate(counts["n"]):
        ax.text(v + 0.12, y, str(int(v)), va="center")
    ax.set_xlabel("Number of sampled destinations")
    ax.set_ylabel("Provincial-level unit")
    ax.set_xlim(0, max(10, int(counts["n"].max())) + 0.6)
    fig.savefig(path)
    plt.close(fig)

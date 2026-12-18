"""Outcomes as ordered categories: random-intercept cumulative-logit models in place of the linear models.

For each emotional outcome (0-3), fit a proportional-odds model with the six dimensions,
expressed place identity, the same controls, and a destination random intercept (30-point
Gauss-Hermite quadrature). Compare with the linear models of the main analysis: signs of
the 24 direct effects, Holm decisions within outcome, path b, and the Wald test of the
sensory-minus-narrative difference in mean direct effects (log-odds scale).

Outputs in --out: result.csv (one row per outcome x term), table.md.

    python experiments/exp_tableS6_ordinal_outcomes.py --data real --out outputs/exp_ordinal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from design_emotion.constructs import DIMENSIONS, GROUPS, MEDIATOR, NARRATIVE, OUTCOMES, SENSORY
from design_emotion.data.loaders import load_analysis_frame
from design_emotion.estimation.design import build_design
from design_emotion.estimation.mediation import ModelSpec, fit_mediation, prepare_frame
from design_emotion.estimation.mixed_ordinal import fit_ordinal_glmm
from design_emotion.estimation.multiplicity import holm
from design_emotion.utils.config import REPO_ROOT, load_config
from design_emotion.utils.io import ensure_dir, to_markdown
from design_emotion.utils.seed import set_seed


def fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/main.yaml")
    p.add_argument("--data", choices=["synthetic", "real"], default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default="outputs/exp_ordinal")
    args = p.parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config, data=args.data)
    out = ensure_dir(Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out)
    spec = ModelSpec.from_config(cfg)
    df = prepare_frame(load_analysis_frame(cfg), spec)
    linear = fit_mediation(df, spec).effects

    X, names = build_design(df, list(DIMENSIONS) + [MEDIATOR], spec.controls)
    X, names = X[:, 1:], names[1:]  # thresholds replace the intercept
    sens = [d for d in DIMENSIONS if GROUPS[d] == SENSORY]
    narr = [d for d in DIMENSIONS if GROUPS[d] == NARRATIVE]
    long, rows = [], []
    for o in OUTCOMES:
        res = fit_ordinal_glmm(df[o].to_numpy(int), X, df[spec.cluster].to_numpy(), names, spec.gh_nodes)
        direct = [res.coef(d) for d in DIMENSIONS]
        p_adj = holm(np.array([x[2] for x in direct]))
        lin = linear.loc[linear.outcome == o].set_index("dimension")
        for k, d in enumerate(DIMENSIONS):
            long.append({"outcome": o, "term": d, "coef": direct[k][0], "se": direct[k][1], "p": direct[k][2], "p_adj": p_adj[k],
                         "linear_coef": lin.loc[d, "direct"], "linear_p_adj": lin.loc[d, "p_adj"]})
        b, b_se, b_p = res.coef(MEDIATOR)
        long.append({"outcome": o, "term": MEDIATOR, "coef": b, "se": b_se, "p": b_p})
        w = {**{d: 1 / 3 for d in sens}, **{d: -1 / 3 for d in narr}}
        c_est, c_se, c_p = res.contrast(w)
        same_sign = sum(np.sign(direct[k][0]) == np.sign(lin.loc[d, "direct"]) for k, d in enumerate(DIMENSIONS))
        same_holm = sum((p_adj[k] < 0.05) == (lin.loc[d, "p_adj"] < 0.05) for k, d in enumerate(DIMENSIONS))
        rows.append({
            "Outcome": o.capitalize(),
            "Converged": res.converged,
            "Path b (log-odds)": f"{b:.3f} ({fmt_p(b_p)})",
            "Direct > 0": f"{sum(x[0] > 0 for x in direct)}/6",
            "Significant after Holm": f"{int((p_adj < 0.05).sum())}/6 (linear {int((lin.p_adj < 0.05).sum())}/6)",
            "Same sign as linear": f"{same_sign}/6",
            "Same Holm decision": f"{same_holm}/6",
            "Sensory - narrative mean direct [95% CI]": f"{c_est:.3f} [{c_est - 1.96 * c_se:.3f}, {c_est + 1.96 * c_se:.3f}], p = {fmt_p(c_p)}",
        })
    pd.DataFrame(long).to_csv(out / "result.csv", index=False)
    table = pd.DataFrame(rows)
    (out / "table.md").write_text(to_markdown(table), encoding="utf-8")
    print(to_markdown(table))


if __name__ == "__main__":
    main()

"""Robustness checks: three platform subsamples, photograph subsample with visual D1-D3, dictionary outcomes."""

from __future__ import annotations

import logging

import yaml

from design_emotion.data.loaders import load_analysis_frame
from design_emotion.estimation.mediation import ModelSpec, fit_mediation
from design_emotion.estimation.robustness import long_effects, run_checks
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.config import REPO_ROOT
from design_emotion.utils.io import write_table

log = logging.getLogger("robustness")


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, out = setup(args)
    checks = []
    for path in cfg["robustness"]:
        with open(REPO_ROOT / path, encoding="utf-8") as fh:
            checks.append(yaml.safe_load(fh))
    df = load_analysis_frame(cfg, visual=True, dictionary=True)
    spec = ModelSpec.from_config(cfg)
    main_fit = fit_mediation(df, spec)
    summary, per_dim, effects = run_checks(df, spec, checks, main_fit.effects, float(cfg["model"]["alpha"]))
    write_table(summary, out / "robustness", "summary")
    write_table(per_dim, out / "robustness", "significance_changes", floatfmt=".0f")
    write_table(long_effects(effects), out / "robustness", "effects", floatfmt=".4g")
    log.info("robustness checks finished: %d", len(checks))


if __name__ == "__main__":
    main()

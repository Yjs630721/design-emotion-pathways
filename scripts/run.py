"""Main estimation: descriptives, path a and outcome models, indirect effects, ICC, LRT, and group bootstrap."""

from __future__ import annotations

import logging

from design_emotion.data.loaders import load_analysis_frame
from design_emotion.estimation.descriptives import descriptive_table, merge_check
from design_emotion.estimation.group_compare import (
    STAT_NAMES,
    cluster_bootstrap,
    group_difference_table,
    group_means,
    hypothesis_summary,
)
from design_emotion.estimation.mediation import ModelSpec, fit_mediation, icc_table, lrt_full_vs_partial
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.io import ensure_dir, write_json, write_table

log = logging.getLogger("run")


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--n-boot", type=int, default=None, help="override bootstrap resamples")
    p.add_argument("--n-jobs", type=int, default=None, help="parallel worker processes for the bootstrap")
    args = p.parse_args()
    cfg, out = setup(args)
    res = ensure_dir(out / "results")
    df = load_analysis_frame(cfg)
    spec = ModelSpec.from_config(cfg)
    alpha = float(cfg["model"]["alpha"])

    write_table(descriptive_table(df), res, "descriptives")
    write_json(merge_check(df, float(cfg["model"]["merge_threshold"])), res / "merge_check.json")

    fit = fit_mediation(df, spec)
    write_table(fit.path_a, res, "path_a", floatfmt=".4g")
    write_table(fit.path_b, res, "path_b", floatfmt=".4g")
    write_table(fit.effects, res, "effects", floatfmt=".4g")
    write_table(group_means(fit), res, "group_means")
    log.info("path a converged: %s", fit.a_model.converged)

    write_table(icc_table(df, spec), res, "icc")
    write_table(lrt_full_vs_partial(df, spec), res, "lrt", floatfmt=".4g")

    n_boot = args.n_boot or int(cfg["bootstrap"]["n"])
    n_jobs = args.n_jobs or int(cfg["bootstrap"].get("n_jobs", 1))
    boot, failed = cluster_bootstrap(df, spec, n_boot, int(cfg.get("seed", 0)), n_jobs)
    diffs = group_difference_table(fit, boot, float(cfg["bootstrap"]["level"]))
    write_table(diffs, res, "group_differences", floatfmt=".4f")
    write_json({"n_boot": n_boot, "failed": failed, "statistics": STAT_NAMES}, res / "bootstrap_info.json")
    write_table(hypothesis_summary(fit, diffs, alpha), res, "hypotheses")
    log.info("main estimation finished (%d bootstrap resamples, %d failed)", n_boot, failed)


if __name__ == "__main__":
    main()

"""Content validity screening of candidate dimensions and assignment to theoretical groups."""

from __future__ import annotations

import logging

from design_emotion.panel.cvr import cvr_table, group_agreement, retention_margin
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.io import read_csv, write_json, write_table

log = logging.getLogger("expert_panel")


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, out = setup(args)
    ratings = read_csv(cfg["paths"]["expert_ratings"])
    table, crit = cvr_table(ratings, cfg["panel"]["alpha"])
    lo, hi = retention_margin(table)
    groups = group_agreement(read_csv(cfg["paths"]["expert_groups"]), cfg["panel"]["agreement_threshold"])
    write_table(table, out / "panel", "cvr")
    write_table(groups, out / "panel", "group_agreement")
    summary = {
        "n_experts": int(ratings["expert_id"].nunique()),
        "critical_cvr": crit,
        "retained": table.loc[table["retained"], "candidate"].tolist(),
        "discarded": table.loc[~table["retained"], "candidate"].tolist(),
        "max_discarded_cvr": lo,
        "min_retained_cvr": hi,
        "all_classified": bool(groups["classified"].all()),
    }
    write_json(summary, out / "panel" / "summary.json")
    log.info("panel: %s", summary)


if __name__ == "__main__":
    main()

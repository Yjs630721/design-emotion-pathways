"""Supplementary Fig. S1: sampled destinations per provincial-level unit."""

from __future__ import annotations

from design_emotion.data.sites import province_counts
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.figures import destinations_figure
from design_emotion.utils.io import ensure_dir, read_csv


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, out = setup(args)
    sites = read_csv(cfg["paths"]["eligible_destinations"])
    destinations_figure(province_counts(sites), ensure_dir(out / "figures") / "figS1.pdf")


if __name__ == "__main__":
    main()

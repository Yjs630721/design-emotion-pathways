"""Fig. 2: group-mean indirect (panel a) and direct (panel b) effects across the four outcomes."""

from __future__ import annotations

from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.figures import group_effects_figure
from design_emotion.utils.io import ensure_dir, read_csv


def main() -> None:
    args = base_parser(__doc__).parse_args()
    _, out = setup(args)
    gm = read_csv(out / "results" / "group_means.csv")
    group_effects_figure(gm, ensure_dir(out / "figures") / "fig2.pdf")


if __name__ == "__main__":
    main()

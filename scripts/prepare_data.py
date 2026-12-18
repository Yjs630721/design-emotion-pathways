"""Generate synthetic raw data, or check that the real raw data are in place."""

from __future__ import annotations

import logging
from pathlib import Path

from design_emotion.data.synthetic import SyntheticSpec, generate
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.io import require_file

log = logging.getLogger("prepare_data")

REAL_INPUTS = ["destinations", "raw_posts", "image_manifest", "expert_ratings", "expert_groups", "coder_validation", "coder_epi", "coder_probes"]


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, _ = setup(args)
    if cfg["data"] == "synthetic":
        s = cfg.get("synthetic", {}) or {}
        spec = SyntheticSpec(seed=int(cfg.get("seed", 2026)), **s)
        root = Path(cfg["paths"]["raw_posts"]).parents[1]
        counts = generate(root, spec)
        log.info("wrote synthetic raw data to %s: %s", root / "raw", counts)
        return
    for key in REAL_INPUTS:
        require_file(cfg["paths"][key])
    require_file(cfg["paths"]["images"])
    log.info("all real raw inputs found")


if __name__ == "__main__":
    main()

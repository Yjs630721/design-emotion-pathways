"""Score usable photographs with CLIP probes and low-level features, then average within entry."""

from __future__ import annotations

import logging
from pathlib import Path

from design_emotion.visual.clip_probes import HFClipEncoder, entry_visual_scores, probe_scores
from design_emotion.visual.lowlevel import features_table
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.config import resolve_resource
from design_emotion.utils.io import read_csv

log = logging.getLogger("extract_visual")


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--backend", choices=["clip", "precomputed"], default=None)
    args = p.parse_args()
    cfg, _ = setup(args)
    paths = cfg["paths"]
    usable = read_csv(paths["images_usable"], dtype={"entry_id": str})
    files = usable["image_file"].tolist()
    backend = args.backend or cfg["visual"]["backend"]
    if backend == "clip":
        probes = resolve_resource(cfg.get("probes"), "probes")
        encoder = HFClipEncoder(probes["model"], device=cfg["visual"].get("device", "cpu"))
        scores = probe_scores(encoder, [Path(paths["images"]) / f for f in files], probes["probes"])
    else:
        scores = read_csv(paths["clip_scores"])
        scores = scores.loc[scores["image_file"].isin(files)].reset_index(drop=True)
    scores.to_csv(paths["image_scores"], index=False)
    low = features_table(paths["images"], files)
    low.to_csv(paths["image_features"], index=False)
    entry = entry_visual_scores(scores, usable, low)
    entry.to_csv(paths["visual_entry"], index=False)
    log.info("scored %d images in %d entries (backend=%s)", len(scores), len(entry), backend)


if __name__ == "__main__":
    main()

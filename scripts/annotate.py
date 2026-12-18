"""Annotate every retained entry three times with the coding manual and aggregate the runs."""

from __future__ import annotations

import logging

from design_emotion.annotation.llm import OpenAIBackend, ReplayBackend, annotate
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.config import resolve_resource
from design_emotion.utils.io import read_csv, write_json

log = logging.getLogger("annotate")


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--backend", choices=["openai", "replay"], default=None)
    p.add_argument("--replay-source", default=None, help="JSONL of stored responses for the replay backend")
    args = p.parse_args()
    cfg, out = setup(args)
    acfg = cfg["annotation"]
    backend_name = args.backend or acfg["backend"]
    if backend_name == "openai":
        backend = OpenAIBackend(acfg["model"], float(acfg["temperature"]))
    else:
        backend = ReplayBackend(args.replay_source or cfg["paths"]["replay_source"])
    entries = read_csv(cfg["paths"]["entries"], dtype={"entry_id": str, "destination_id": str})
    codes, stats = annotate(entries, resolve_resource(cfg.get("codebook"), "codebook"), backend, cfg["paths"]["annotation_cache"], runs=int(acfg["runs"]))
    keep = ["entry_id", "destination_id", "platform", "year", "posted_at", "n_chars", "has_photo", "n_photos"]
    annotated = entries[keep].merge(codes, on="entry_id", how="inner")
    annotated.to_csv(cfg["paths"]["entries_annotated"], index=False)
    write_json({"n": len(annotated), "backend": backend_name, **stats}, out / "results" / "annotation_stats.json")
    log.info("annotated %d entries; %s", len(annotated), stats)


if __name__ == "__main__":
    main()

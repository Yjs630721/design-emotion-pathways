"""Dictionary-based emotion scores used as an alternative outcome measure."""

from __future__ import annotations

import logging

from design_emotion.emotion.dictionary import score_texts
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.config import resolve_resource
from design_emotion.utils.io import read_csv

log = logging.getLogger("score_dictionary")


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, _ = setup(args)
    entries = read_csv(cfg["paths"]["entries"], dtype={"entry_id": str})
    scores = score_texts(entries["text"], resolve_resource(cfg.get("lexicon"), "lexicon"))
    scores.insert(0, "entry_id", entries["entry_id"])
    scores.to_csv(cfg["paths"]["emotion_dictionary"], index=False)
    log.info("dictionary scores for %d entries", len(scores))


if __name__ == "__main__":
    main()

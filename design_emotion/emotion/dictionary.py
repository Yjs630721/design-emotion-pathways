"""Lexicon hits with a short negation window, mapped to the 0-3 intensity scale."""

from __future__ import annotations

import pandas as pd

from design_emotion.constructs import OUTCOMES


PUNCTUATION = set("，。！？；：、,.!?;:\n")


def weighted_hits(text: str, terms: dict[str, float], negators: list[str], window: int, stop_at_punctuation: bool = True) -> float:
    """Sum term weights over all non-negated occurrences (substring match).

    An occurrence is negated when a negator ends within ``window`` characters before it; with
    ``stop_at_punctuation`` the window does not reach across a punctuation mark.
    """
    total = 0.0
    for term, w in terms.items():
        start = 0
        while True:
            i = text.find(term, start)
            if i < 0:
                break
            lo = max(0, i - window - max((len(n) for n in negators), default=0) + 1)
            prefix = text[lo:i]
            if stop_at_punctuation:
                cut = max((k for k, ch in enumerate(prefix) if ch in PUNCTUATION), default=-1)
                prefix = prefix[cut + 1 :]
            negated = any(n in prefix[-(window + len(n) - 1):] for n in negators)
            if not negated:
                total += float(w)
            start = i + len(term)
    return total


def to_intensity(hits: float, thresholds: list[float]) -> int:
    """Map weighted hits to 0-3 using ascending thresholds for scores 1, 2, 3."""
    return int(sum(hits >= t for t in thresholds))


def score_texts(texts: pd.Series, lexicon: dict) -> pd.DataFrame:
    """Score each text on the four emotional dimensions; columns are named ``<outcome>_dict``."""
    negators = lexicon.get("negators", [])
    window = int(lexicon.get("negation_window", 3))
    stop = bool(lexicon.get("stop_at_punctuation", True))
    thresholds = lexicon.get("thresholds", [1, 2, 3])
    out = {}
    for o in OUTCOMES:
        terms = lexicon["emotions"][o]
        out[f"{o}_dict"] = [to_intensity(weighted_hits(str(t), terms, negators, window, stop), thresholds) for t in texts]
    return pd.DataFrame(out, index=texts.index)

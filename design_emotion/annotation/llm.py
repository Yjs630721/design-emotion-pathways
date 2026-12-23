"""Annotation backends and the three-run annotation loop with a JSONL response cache."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Protocol

import pandas as pd

from design_emotion.annotation.aggregate import aggregate_runs
from design_emotion.annotation.codebook import build_system_prompt, build_user_prompt, check_codebook
from design_emotion.constructs import BINARY_VARS, GRADED_VARS
from design_emotion.utils.io import ensure_dir

log = logging.getLogger(__name__)


class Backend(Protocol):
    """Anything that maps (entry id, run, system prompt, user prompt) to a raw text response."""

    def complete(self, entry_id: str, run: int, system: str, user: str) -> str: ...


class OpenAIBackend:
    """Chat-completions backend (requires ``pip install -e .[llm]`` and ``OPENAI_API_KEY``)."""

    def __init__(self, model: str = "gpt-4.1-2025-04-14", temperature: float = 0.2) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("The OpenAI backend needs `pip install -e .[llm]`.") from exc
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def complete(self, entry_id: str, run: int, system: str, user: str) -> str:  # pragma: no cover - network
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""


class ReplayBackend:
    """Serve responses from a JSONL file of ``{"entry_id", "run", "response"}`` records."""

    def __init__(self, path: str | Path) -> None:
        self.store: dict[tuple[str, int], str] = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    self.store[(str(rec["entry_id"]), int(rec["run"]))] = rec["response"]

    def complete(self, entry_id: str, run: int, system: str, user: str) -> str:
        key = (str(entry_id), int(run))
        if key not in self.store:
            raise KeyError(f"no stored response for entry {entry_id}, run {run}")
        return self.store[key]


_JSON = re.compile(r"\{.*\}", flags=re.DOTALL)


def parse_response(text: str) -> dict[str, int]:
    """Extract and validate the JSON object returned by the model."""
    m = _JSON.search(text)
    if not m:
        raise ValueError(f"no JSON object in response: {text[:80]!r}")
    obj = json.loads(m.group(0))
    out: dict[str, int] = {}
    for k in BINARY_VARS:
        v = int(obj[k])
        if v not in (0, 1):
            raise ValueError(f"{k}={v} is not binary")
        out[k] = v
    for k in GRADED_VARS:
        v = int(obj[k])
        if not 0 <= v <= 3:
            raise ValueError(f"{k}={v} is outside 0-3")
        out[k] = v
    return out


def _load_cache(path: Path) -> dict[tuple[str, int], str]:
    cache: dict[tuple[str, int], str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[(str(rec["entry_id"]), int(rec["run"]))] = rec["response"]
    return cache


def annotate(
    entries: pd.DataFrame,
    codebook: dict,
    backend: Backend,
    cache_path: str | Path,
    runs: int = 3,
    max_retries: int = 2,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Annotate every entry ``runs`` times, caching raw responses, and aggregate the runs.

    Returns the per-entry codes (one column per annotated variable) and aggregation statistics.
    """
    check_codebook(codebook)
    system = build_system_prompt(codebook)
    cache_path = Path(cache_path)
    ensure_dir(cache_path.parent)
    cache = _load_cache(cache_path)
    parsed: list[dict] = []
    with open(cache_path, "a", encoding="utf-8") as fh:
        for eid, text in zip(entries["entry_id"].astype(str), entries["text"].astype(str)):
            user = build_user_prompt(text)
            for r in range(runs):
                raw = cache.get((eid, r))
                result = None
                for attempt in range(max_retries + 1):
                    if raw is None:
                        raw = backend.complete(eid, r, system, user)
                        fh.write(json.dumps({"entry_id": eid, "run": r, "response": raw}, ensure_ascii=False) + "\n")
                        cache[(eid, r)] = raw
                    try:
                        result = parse_response(raw)
                        break
                    except (ValueError, KeyError, json.JSONDecodeError) as exc:
                        log.warning("entry %s run %d attempt %d: %s", eid, r, attempt, exc)
                        raw = None
                if result is None:
                    raise RuntimeError(f"entry {eid} run {r}: no valid response after retries")
                parsed.append({"entry_id": eid, "run": r, **result})
    runs_df = pd.DataFrame(parsed)
    return aggregate_runs(runs_df)


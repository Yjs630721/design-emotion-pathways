"""Rule-based screening of raw posts and non-reversible anonymization of authors."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Iterable

import pandas as pd

from design_emotion.constructs import PLATFORMS

REASONS = ("out_of_window", "transactional", "promotional", "duplicate", "unrelated")

_PUNCT = re.compile(r"[\s\W_]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Lower-case and strip whitespace and punctuation for duplicate detection."""
    return _PUNCT.sub("", str(text).lower())


def _has_any(text: str, terms: Iterable[str]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def classify_content(text: str, destination_name: str, rules: dict) -> str | None:
    """Return a removal reason for content-level rules, or ``None`` if the post is kept.

    Order: promotional, transactional (price/order/refund terms with no experience terms),
    unrelated (no experience term and no mention of the destination, or too short).
    """
    text = str(text) if isinstance(text, str) else ""
    if _has_any(text, rules["promotional"]):
        return "promotional"
    has_experience = _has_any(text, rules["experience"])
    if _has_any(text, rules["transactional"]) and not has_experience:
        return "transactional"
    mentions_site = bool(destination_name) and destination_name in text
    if len(normalize_text(text)) < rules.get("min_chars", 0) or not (has_experience or mentions_site):
        return "unrelated"
    return None


def screen_posts(raw: pd.DataFrame, destinations: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Screen raw posts from eligible destinations.

    Returns:
        retained: posts kept, with a ``removal_reason`` column dropped.
        log: one row per post with its platform and removal reason (``None`` if kept).
    """
    names = dict(zip(destinations["destination_id"], destinations["name"]))
    df = raw.loc[raw["destination_id"].isin(names)].copy()
    # Earliest post wins when texts are duplicated.
    df = df.sort_values(["posted_at", "post_id"], kind="mergesort")
    dates = pd.to_datetime(df["posted_at"])
    start, end = pd.Timestamp(rules["window"]["start"]), pd.Timestamp(rules["window"]["end"])
    reason = pd.Series([None] * len(df), index=df.index, dtype=object)
    reason[(dates < start) | (dates > end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))] = "out_of_window"
    seen: set[str] = set()
    for idx, row in df.iterrows():
        if reason[idx] is not None:
            continue
        r = classify_content(row["text"], names.get(row["destination_id"], ""), rules)
        if r is None:
            key = normalize_text(row["text"])
            if key in seen:
                r = "duplicate"
            else:
                seen.add(key)
        reason[idx] = r
    df["removal_reason"] = reason
    log = df[["post_id", "platform", "destination_id", "removal_reason"]].copy()
    retained = df.loc[df["removal_reason"].isna()].drop(columns="removal_reason")
    return retained.reset_index(drop=True), log.reset_index(drop=True)


def collection_record(log: pd.DataFrame, entries: pd.DataFrame, images_usable: pd.DataFrame) -> pd.DataFrame:
    """Build the per-platform collection record (raw, removed by reason, retained, photos, images)."""
    rows = []
    for plat in list(PLATFORMS) + ["total"]:
        sub = log if plat == "total" else log.loc[log["platform"] == plat]
        ent = entries if plat == "total" else entries.loc[entries["platform"] == plat]
        img = images_usable if plat == "total" else images_usable.loc[images_usable["platform"] == plat]
        row = {"Platform": plat.capitalize() if plat == "total" else plat, "Raw": len(sub)}
        for r in REASONS:
            row[r.replace("_", " ").capitalize()] = int((sub["removal_reason"] == r).sum())
        row["Removed"] = int(sub["removal_reason"].notna().sum())
        row["Retained"] = len(ent)
        row["With photographs"] = int(ent["has_photo"].sum())
        row["Usable images"] = len(img)
        rows.append(row)
    return pd.DataFrame(rows)


def make_author_codes(user_ids: pd.Series, key: bytes | None = None) -> pd.Series:
    """Replace user identifiers with keyed hashes; the random key is never stored.

    Codes are consistent within one call, so posts by the same author share a code,
    but they cannot be mapped back to the original identifiers.
    """
    key = key if key is not None else secrets.token_bytes(32)
    codes = {
        uid: "A" + hmac.new(key, str(uid).encode("utf-8"), hashlib.sha256).hexdigest()[:16]
        for uid in pd.unique(user_ids)
    }
    return user_ids.map(codes)


def build_entries(retained: pd.DataFrame) -> pd.DataFrame:
    """Turn retained posts into the entry table (anonymized author, year, length, photo flag)."""
    out = pd.DataFrame(
        {
            "entry_id": retained["post_id"].astype(str),
            "destination_id": retained["destination_id"].astype(str),
            "platform": retained["platform"].astype(str),
            "author_code": make_author_codes(retained["user_id"]),
            "posted_at": retained["posted_at"].astype(str),
            "year": pd.to_datetime(retained["posted_at"]).dt.year.astype(int),
            "text": retained["text"].astype(str),
        }
    )
    photos = retained["photo_files"].fillna("").astype(str)
    out["n_photos"] = photos.map(lambda s: len([p for p in s.split(";") if p]))
    out["has_photo"] = (out["n_photos"] > 0).astype(int)
    out["n_chars"] = out["text"].map(lambda s: len(normalize_text(s)))
    return out

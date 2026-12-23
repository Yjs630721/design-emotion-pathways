"""Exclusion of photographs that contain identifiable human faces."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


def detect_faces_opencv(paths: Sequence[str | Path], min_size: int = 24) -> list[bool]:
    """Flag images containing at least one frontal face with OpenCV's Haar cascade.

    Requires the optional ``opencv-python`` dependency.
    """
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("Face detection needs `pip install -e .[faces]`.") from exc
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    flags = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            flags.append(False)
            continue
        faces = cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
        flags.append(len(faces) > 0)
    return flags


def usable_images(manifest: pd.DataFrame, entries: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep images of retained entries without faces.

    Args:
        manifest: columns ``image_file``, ``post_id``, ``has_face``.
        entries: retained entry table with ``entry_id`` and ``platform``.

    Returns:
        usable image table (``image_file``, ``entry_id``, ``platform``) and the number of face exclusions.
    """
    m = manifest.copy()
    m["entry_id"] = m["post_id"].astype(str)
    m = m.merge(entries[["entry_id", "platform"]], on="entry_id", how="inner")
    n_faces = int(m["has_face"].astype(bool).sum())
    keep = m.loc[~m["has_face"].astype(bool), ["image_file", "entry_id", "platform"]]
    return keep.reset_index(drop=True), n_faces

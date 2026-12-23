"""Low-level visual features for convergent comparison: color statistics, texture contrast, edge density."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

FEATURES = ("hue_mean", "saturation_mean", "value_mean", "value_sd", "colorfulness", "texture_contrast", "edge_density")


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as float RGB in [0, 1]."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=float) / 255.0


def color_stats(rgb: np.ndarray) -> dict[str, float]:
    """HSV channel statistics and Hasler-Suesstrunk colorfulness."""
    with Image.fromarray((rgb * 255).astype(np.uint8)) as im:
        hsv = np.asarray(im.convert("HSV"), dtype=float) / 255.0
    r, g, b = rgb[..., 0] * 255, rgb[..., 1] * 255, rgb[..., 2] * 255
    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return {
        "hue_mean": float(hsv[..., 0].mean()),
        "saturation_mean": float(hsv[..., 1].mean()),
        "value_mean": float(hsv[..., 2].mean()),
        "value_sd": float(hsv[..., 2].std()),
        "colorfulness": float(colorfulness),
    }


def texture_contrast(gray: np.ndarray, levels: int = 16) -> float:
    """Gray-level co-occurrence contrast at horizontal offset (0, 1)."""
    q = np.clip((gray * levels).astype(int), 0, levels - 1)
    a, b = q[:, :-1].ravel(), q[:, 1:].ravel()
    glcm = np.zeros((levels, levels))
    np.add.at(glcm, (a, b), 1)
    glcm = glcm + glcm.T
    glcm /= glcm.sum()
    i, j = np.indices(glcm.shape)
    return float(((i - j) ** 2 * glcm).sum())


def edge_density(gray: np.ndarray, rel_threshold: float = 0.2) -> float:
    """Share of pixels whose Sobel gradient magnitude exceeds ``rel_threshold`` of the maximum."""
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    if mag.max() == 0:
        return 0.0
    return float((mag > rel_threshold * mag.max()).mean())


def image_features(path: str | Path) -> dict[str, float]:
    """All low-level features for one image."""
    rgb = load_rgb(path)
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    return {**color_stats(rgb), "texture_contrast": texture_contrast(gray), "edge_density": edge_density(gray)}


def features_table(image_dir: str | Path, files: Iterable[str]) -> pd.DataFrame:
    """Compute low-level features for each listed image file."""
    image_dir = Path(image_dir)
    rows = [{"image_file": f, **image_features(image_dir / f)} for f in files]
    return pd.DataFrame(rows, columns=["image_file", *FEATURES])

"""Zero-shot probe scoring: similarity to a presence probe minus similarity to an absence probe."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from design_emotion.constructs import VISUAL_DIMENSIONS


class Encoder(Protocol):
    """Joint image-text embedding model."""

    def encode_images(self, paths: Sequence[str | Path]) -> np.ndarray: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class HFClipEncoder:
    """Hugging Face CLIP encoder (requires ``pip install -e .[clip]``)."""

    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", device: str = "cpu", batch_size: int = 32) -> None:
        try:
            import torch  # type: ignore
            from transformers import CLIPModel, CLIPProcessor  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("CLIP scoring needs `pip install -e .[clip]`.") from exc
        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.device = device
        self.batch_size = batch_size

    def encode_images(self, paths: Sequence[str | Path]) -> np.ndarray:  # pragma: no cover - needs weights
        from PIL import Image

        out = []
        for i in range(0, len(paths), self.batch_size):
            ims = [Image.open(p).convert("RGB") for p in paths[i : i + self.batch_size]]
            inputs = self.processor(images=ims, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(self.model.get_image_features(**inputs).cpu().numpy())
        return np.concatenate(out)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - needs weights
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True).to(self.device)
        with self.torch.no_grad():
            return self.model.get_text_features(**inputs).cpu().numpy()


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def probe_scores(encoder: Encoder, image_paths: Sequence[str | Path], probes: dict) -> pd.DataFrame:
    """Score each image on each visual dimension as cos(image, presence) - cos(image, absence)."""
    img = _normalize(encoder.encode_images(image_paths))
    out = pd.DataFrame({"image_file": [Path(p).name for p in image_paths]})
    for d in VISUAL_DIMENSIONS:
        txt = _normalize(encoder.encode_texts([probes[d]["presence"], probes[d]["absence"]]))
        sims = img @ txt.T
        out[d] = sims[:, 0] - sims[:, 1]
    return out


def entry_visual_scores(image_scores: pd.DataFrame, usable: pd.DataFrame, lowlevel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Average image-level scores within entry; entries without usable images are absent (not imputed)."""
    m = usable[["image_file", "entry_id"]].merge(image_scores, on="image_file", how="inner")
    if lowlevel is not None:
        m = m.merge(lowlevel, on="image_file", how="left")
    cols = [c for c in m.columns if c not in ("image_file", "entry_id")]
    agg = m.groupby("entry_id")[cols].mean().reset_index()
    agg = agg.rename(columns={d: f"{d}_vis" for d in VISUAL_DIMENSIONS})
    agg["n_images"] = m.groupby("entry_id").size().reindex(agg["entry_id"]).to_numpy()
    return agg

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import open_clip
from PIL import Image


@dataclass
class ClipModel:
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    device: str = "cpu"


class Embedder:
    def __init__(self, config: ClipModel):
        self.config = config
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.model_name, pretrained=config.pretrained, device=config.device
        )
        model.eval()
        self.model = model
        self.preprocess = preprocess

    def encode_images(self, paths: Iterable[Path], batch_size: int = 16) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        batch = []
        for path in paths:
            image = Image.open(path).convert("RGB")
            batch.append(self.preprocess(image))
            if len(batch) == batch_size:
                vectors.extend(self._run_batch(batch))
                batch = []
        if batch:
            vectors.extend(self._run_batch(batch))
        return vectors

    def _run_batch(self, batch_tensors) -> list[np.ndarray]:
        with torch.no_grad():
            tensor = torch.stack(batch_tensors).to(self.config.device)
            feats = self.model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        feats = feats.cpu().numpy().astype(np.float32)
        return [row for row in feats]

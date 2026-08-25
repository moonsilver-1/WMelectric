from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def load_image_views(paths: list[Path], image_size: int = 224) -> torch.Tensor:
    views: list[torch.Tensor] = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
            array = np.asarray(rgb, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        views.append((tensor - IMAGENET_MEAN) / IMAGENET_STD)
    return torch.stack(views)


def standardize(values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (values - mean) / std.clamp_min(1e-6)

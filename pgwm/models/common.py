from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    history_length: int = 168
    forecast_length: int = 24
    energy_dim: int = 4
    weather_dim: int = 4
    control_dim: int = 2
    context_dim: int = 8
    visual_dim: int = 384
    latent_dim: int = 64
    interaction_dim: int = 32
    d_model: int = 256
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    patch_length: int = 24
    vision_backbone: str = "precomputed"
    vision_model_name: str = "facebook/dinov2-small"

    def __post_init__(self) -> None:
        if self.latent_dim < 2 or self.latent_dim % 2:
            raise ValueError("latent_dim must be an even integer >= 2")
        if self.d_model % self.num_heads:
            raise ValueError("d_model must be divisible by num_heads")


class MLP(nn.Sequential):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )


class CausalTransformerEncoder(nn.Module):
    def __init__(self, input_dim: int, config: ModelConfig) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, config.d_model)
        self.position = nn.Parameter(torch.zeros(1, max(config.history_length, 512), config.d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, config.num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = sequence.shape[1]
        if length > self.position.shape[1]:
            raise ValueError(f"sequence length {length} exceeds positional capacity")
        hidden = self.input_projection(sequence) + self.position[:, :length]
        mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=sequence.device), diagonal=1
        )
        encoded = self.encoder(hidden, mask=mask)
        encoded = self.norm(encoded)
        return encoded, encoded[:, -1]


class VisionEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.mode = config.vision_backbone
        self.output_dim = config.visual_dim
        self.backbone: nn.Module | None = None
        if self.mode == "tiny":
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(32, config.visual_dim),
            )
        elif self.mode == "dinov2":
            from transformers import Dinov2Model

            backbone = Dinov2Model.from_pretrained(config.vision_model_name)
            backbone.requires_grad_(False)
            backbone.eval()
            self.backbone = backbone
        elif self.mode != "precomputed":
            raise ValueError(f"unsupported vision backbone: {self.mode}")

    def train(self, mode: bool = True) -> "VisionEncoder":
        super().train(mode)
        if self.mode == "dinov2" and self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(
        self,
        visual_features: torch.Tensor,
        visual_features_valid: torch.Tensor,
        images: torch.Tensor,
    ) -> torch.Tensor:
        if bool(visual_features_valid.all()):
            return visual_features
        if self.mode == "precomputed":
            raise ValueError("precomputed vision mode received samples without embeddings")
        batch, views, channels, height, width = images.shape
        flat_images = images.reshape(batch * views, channels, height, width)
        if self.mode == "dinov2":
            assert self.backbone is not None
            with torch.no_grad():
                result = self.backbone(pixel_values=flat_images)
                encoded = result.last_hidden_state[:, 0]
        else:
            assert self.backbone is not None
            encoded = self.backbone(flat_images)
        return encoded.reshape(batch, views, -1).mean(dim=1)


def prefixed(batch: dict[str, torch.Tensor], key: str, prefix: str) -> torch.Tensor:
    prefixed_key = f"{prefix}{key}" if prefix else key
    if prefixed_key in batch:
        return batch[prefixed_key]
    return batch[key]

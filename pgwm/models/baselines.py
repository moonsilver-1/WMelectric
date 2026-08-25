from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as functional

from .common import CausalTransformerEncoder, MLP, ModelConfig, VisionEncoder, prefixed


class PairedPredictionModel(nn.Module):
    def _predict(self, batch: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        output = self._predict(batch, "")
        base = self._predict(batch, "base_")
        output["base_prediction"] = base["prediction"]
        return output


class PatchTSTForecaster(PairedPredictionModel):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        patch_length = min(config.patch_length, config.history_length)
        self.patch_projection = nn.Conv1d(
            config.energy_dim,
            config.d_model,
            kernel_size=patch_length,
            stride=max(1, patch_length // 2),
        )
        layer = nn.TransformerEncoderLayer(
            config.d_model,
            config.num_heads,
            config.d_model * 4,
            config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, config.num_layers, enable_nested_tensor=False
        )
        self.condition = nn.Linear(config.weather_dim + config.control_dim, config.d_model)
        self.head = MLP(config.d_model * 2, config.d_model, config.energy_dim)

    def _predict(self, batch: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        history = prefixed(batch, "history_energy", prefix).transpose(1, 2)
        patches = self.patch_projection(history).transpose(1, 2)
        encoded = self.encoder(patches).mean(dim=1)
        conditions = torch.cat(
            [prefixed(batch, "future_weather", prefix), prefixed(batch, "future_control", prefix)],
            dim=-1,
        )
        condition = self.condition(conditions)
        state = encoded[:, None, :].expand(-1, conditions.shape[1], -1)
        return {"prediction": self.head(torch.cat([state, condition], dim=-1))}


class TimesNetForecaster(PairedPredictionModel):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.energy_dim, config.d_model)
        self.temporal_convs = nn.ModuleList(
            [
                nn.Conv1d(config.d_model, config.d_model, kernel_size=kernel, padding=kernel // 2)
                for kernel in (3, 5, 7)
            ]
        )
        self.condition = nn.Linear(config.weather_dim + config.control_dim, config.d_model)
        self.head = MLP(config.d_model * 2 + 1, config.d_model, config.energy_dim)

    def _predict(self, batch: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        history_energy = prefixed(batch, "history_energy", prefix)
        hidden = self.input_projection(history_energy).transpose(1, 2)
        periodic = torch.stack(
            [functional.gelu(conv(hidden)) for conv in self.temporal_convs]
        ).mean(0)
        state = periodic.mean(dim=-1)
        spectrum = torch.fft.rfft(history_energy, dim=1).abs().mean(dim=(1, 2), keepdim=False)[:, None]
        conditions = torch.cat(
            [prefixed(batch, "future_weather", prefix), prefixed(batch, "future_control", prefix)],
            dim=-1,
        )
        condition = self.condition(conditions)
        repeated = state[:, None, :].expand(-1, conditions.shape[1], -1)
        spectral = spectrum[:, None, :].expand(-1, conditions.shape[1], -1)
        return {"prediction": self.head(torch.cat([repeated, condition, spectral], dim=-1))}


class ConditionalTransformerForecaster(PairedPredictionModel):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.history_encoder = CausalTransformerEncoder(
            config.energy_dim + config.weather_dim + config.control_dim, config
        )
        self.query_projection = nn.Linear(config.weather_dim + config.control_dim, config.d_model)
        layer = nn.TransformerDecoderLayer(
            config.d_model,
            config.num_heads,
            config.d_model * 4,
            config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, config.num_layers)
        self.head = nn.Linear(config.d_model, config.energy_dim)

    def _predict(self, batch: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        history_energy = prefixed(batch, "history_energy", prefix)
        history_weather = prefixed(batch, "history_weather", prefix)
        history_control = prefixed(batch, "history_control", prefix)
        memory, _ = self.history_encoder(
            torch.cat([history_energy, history_weather, history_control], dim=-1)
        )
        future = torch.cat(
            [prefixed(batch, "future_weather", prefix), prefixed(batch, "future_control", prefix)],
            dim=-1,
        )
        query = self.query_projection(future)
        return {"prediction": self.head(self.decoder(query, memory))}


class BlackBoxWorldModel(PairedPredictionModel):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.history_encoder = CausalTransformerEncoder(config.energy_dim, config)
        self.vision = VisionEncoder(config)
        self.vision_projection = nn.Linear(config.visual_dim, config.d_model)
        self.state_encoder = MLP(config.d_model * 2, config.d_model * 2, config.latent_dim)
        self.condition = nn.Linear(config.weather_dim + config.control_dim, config.d_model)
        self.dynamics = MLP(config.latent_dim + config.d_model, config.d_model * 2, config.latent_dim)
        self.decoder = MLP(config.latent_dim, config.d_model, config.energy_dim)

    def _predict(self, batch: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        _, history = self.history_encoder(prefixed(batch, "history_energy", prefix))
        visual = self.vision(
            prefixed(batch, "visual_features", prefix),
            prefixed(batch, "visual_features_valid", prefix),
            prefixed(batch, "images", prefix),
        )
        latent = self.state_encoder(
            torch.cat([history, self.vision_projection(visual)], dim=-1)
        )
        future = torch.cat(
            [prefixed(batch, "future_weather", prefix), prefixed(batch, "future_control", prefix)],
            dim=-1,
        )
        condition = self.condition(future)
        predictions: list[torch.Tensor] = []
        latents: list[torch.Tensor] = []
        for step in range(future.shape[1]):
            latent = latent + self.dynamics(torch.cat([latent, condition[:, step]], dim=-1))
            latents.append(latent)
            predictions.append(self.decoder(latent))
        prediction = torch.stack(predictions, dim=1)
        latent_sequence = torch.stack(latents, dim=1)
        return {"prediction": prediction, "latent": latent, "predicted_latents": latent_sequence}

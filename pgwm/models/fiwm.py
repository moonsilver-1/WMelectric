from __future__ import annotations

import torch
from torch import nn

from .baselines import PairedPredictionModel
from .common import CausalTransformerEncoder, MLP, ModelConfig, VisionEncoder, prefixed


class FactorizedInterventionalWorldModel(PairedPredictionModel):
    def __init__(self, config: ModelConfig, *, variant: str = "default") -> None:
        super().__init__()
        self.config = config
        self.variant = variant
        self.history_encoder = CausalTransformerEncoder(
            config.energy_dim + config.weather_dim + config.control_dim, config
        )
        self.vision = VisionEncoder(config)
        self.vision_projection = nn.Linear(config.visual_dim, config.d_model)
        self.context_projection = nn.Linear(config.context_dim, config.d_model)
        self.state_encoder = MLP(config.d_model * 3, config.d_model * 2, config.latent_dim)
        self.weather_projection = nn.Linear(config.weather_dim, config.d_model)
        self.control_projection = nn.Linear(config.control_dim, config.d_model)
        self.base_dynamics = MLP(
            config.latent_dim + config.d_model * 2,
            config.d_model * 2,
            config.latent_dim,
        )
        self.static_mechanism = MLP(
            config.latent_dim + config.d_model, config.d_model * 2, config.latent_dim
        )
        self.weather_mechanism = MLP(
            config.latent_dim + config.d_model, config.d_model * 2, config.latent_dim
        )
        self.control_mechanism = MLP(
            config.latent_dim + config.d_model, config.d_model * 2, config.latent_dim
        )
        self.shared_dynamics = MLP(
            config.latent_dim + config.d_model * 3, config.d_model * 2, config.latent_dim
        )
        if config.interaction_dim > 0:
            self.interaction = nn.Sequential(
                nn.Linear(config.latent_dim * 3, config.interaction_dim),
                nn.GELU(),
                nn.Linear(config.interaction_dim, config.latent_dim),
            )
        else:
            self.interaction = None
        half = config.latent_dim // 2
        self.environment_head = MLP(half, config.d_model, 4)
        self.energy_head = MLP(half, config.d_model, 4)
        self.energy_decoder = MLP(config.latent_dim, config.d_model, config.energy_dim)
        self.target_encoder = MLP(config.energy_dim, config.d_model, config.latent_dim)

    def _static_feature(
        self,
        visual: torch.Tensor,
        context: torch.Tensor,
        base_visual: torch.Tensor,
        base_context: torch.Tensor,
        *,
        is_base: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        visual_feature = self.vision_projection(visual)
        context_feature = self.context_projection(context)
        if self.variant == "explicit_context":
            base_feature = self.context_projection(base_context)
            delta = torch.zeros_like(context_feature) if is_base else context_feature - base_feature
            return context_feature, delta, context_feature
        if self.variant == "no_image":
            zeros = torch.zeros_like(visual_feature)
            return zeros, zeros, zeros
        base_feature = self.vision_projection(base_visual)
        delta = torch.zeros_like(visual_feature) if is_base else visual_feature - base_feature
        return visual_feature, delta, torch.zeros_like(visual_feature)

    def _predict(self, batch: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        history_sequence = torch.cat(
            [
                prefixed(batch, "history_energy", prefix),
                prefixed(batch, "history_weather", prefix),
                prefixed(batch, "history_control", prefix),
            ],
            dim=-1,
        )
        _, history = self.history_encoder(history_sequence)
        visual = self.vision(
            prefixed(batch, "visual_features", prefix),
            prefixed(batch, "visual_features_valid", prefix),
            prefixed(batch, "images", prefix),
        )
        context = prefixed(batch, "context", prefix)
        if prefix:
            base_visual = visual
            base_context = context
        else:
            base_visual = self.vision(
                prefixed(batch, "visual_features", "base_"),
                prefixed(batch, "visual_features_valid", "base_"),
                prefixed(batch, "images", "base_"),
            )
            base_context = prefixed(batch, "context", "base_")
        static_for_state, static_for_mechanism, explicit_context = self._static_feature(
            visual,
            context,
            base_visual,
            base_context,
            is_base=bool(prefix),
        )
        latent = self.state_encoder(
            torch.cat([history, static_for_state, explicit_context], dim=-1)
        )
        initial_latent = latent
        future_weather = prefixed(batch, "future_weather", prefix)
        future_control = prefixed(batch, "future_control", prefix)
        weather_features = self.weather_projection(future_weather)
        control_features = self.control_projection(future_control)
        if prefix:
            weather_deltas = torch.zeros_like(weather_features)
            control_deltas = torch.zeros_like(control_features)
        else:
            weather_deltas = weather_features - self.weather_projection(
                prefixed(batch, "future_weather", "base_")
            )
            control_deltas = control_features - self.control_projection(
                prefixed(batch, "future_control", "base_")
            )
        mask = batch["intervention_mask"] if not prefix else torch.zeros_like(batch["intervention_mask"])

        predictions: list[torch.Tensor] = []
        latents: list[torch.Tensor] = []
        raw_updates: list[torch.Tensor] = []
        routed_updates: list[torch.Tensor] = []
        for step in range(future_weather.shape[1]):
            static_update = self.static_mechanism(
                torch.cat([latent, static_for_mechanism], dim=-1)
            )
            weather_update = self.weather_mechanism(
                torch.cat([latent, weather_deltas[:, step]], dim=-1)
            )
            control_update = self.control_mechanism(
                torch.cat([latent, control_deltas[:, step]], dim=-1)
            )
            mechanism_updates = torch.stack(
                [static_update, weather_update, control_update], dim=1
            )
            routed = mechanism_updates * mask[:, :, None]
            if self.variant == "shared_dynamics":
                delta = self.shared_dynamics(
                    torch.cat(
                        [
                            latent,
                            static_for_mechanism,
                            weather_features[:, step],
                            control_features[:, step],
                        ],
                        dim=-1,
                    )
                )
            else:
                delta = self.base_dynamics(
                    torch.cat(
                        [latent, weather_features[:, step], control_features[:, step]],
                        dim=-1,
                    )
                ) + routed.sum(dim=1)
                if self.interaction is not None and self.variant != "no_interaction":
                    delta = delta + self.interaction(routed.flatten(1))
            latent = latent + delta
            predictions.append(self.energy_decoder(latent))
            latents.append(latent)
            raw_updates.append(mechanism_updates)
            routed_updates.append(routed)

        latent_sequence = torch.stack(latents, dim=1)
        encoded_targets = self.target_encoder(prefixed(batch, "target_energy", prefix))
        target_latents = encoded_targets.detach()
        half = self.config.latent_dim // 2
        return {
            "prediction": torch.stack(predictions, dim=1),
            "latent": initial_latent,
            "predicted_latents": latent_sequence,
            "target_latents": target_latents,
            "target_reconstruction": self.energy_decoder(encoded_targets),
            "mechanism_updates": torch.stack(raw_updates, dim=1),
            "routed_mechanism_updates": torch.stack(routed_updates, dim=1),
            "active_mechanisms": mask,
            "environment_reconstruction": self.environment_head(initial_latent[:, :half]),
            "energy_reconstruction": self.energy_head(initial_latent[:, half:]),
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        output = self._predict(batch, "")
        base = self._predict(batch, "base_")
        output["base_prediction"] = base["prediction"]
        return output

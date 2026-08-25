from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class LossConfig:
    forecast_weight: float = 1.0
    dynamics_weight: float = 0.1
    environment_weight: float = 0.1
    energy_weight: float = 0.1
    pair_weight: float = 1.0
    stability_weight: float = 0.05
    temporal_weight: float = 0.05
    regularization_weight: float = 1e-4


def _zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def compute_losses(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: LossConfig,
) -> dict[str, torch.Tensor]:
    prediction = output["prediction"]
    forecast = functional.l1_loss(prediction, batch["target_energy"])
    zero = _zero(prediction)

    pair = zero
    if "base_prediction" in output:
        valid = batch["pair_valid"].bool()
        if bool(valid.any()):
            predicted_effect = output["prediction"][valid] - output["base_prediction"][valid]
            target_effect = batch["target_energy"][valid] - batch["base_target_energy"][valid]
            pair = functional.l1_loss(predicted_effect, target_effect)

    dynamics = zero
    if "predicted_latents" in output and "target_latents" in output:
        dynamics = functional.l1_loss(output["predicted_latents"], output["target_latents"])

    environment = zero
    if "environment_reconstruction" in output:
        environment_target = torch.stack(
            [
                batch["history_weather"][:, -1, 0],
                batch["history_energy"][:, -1, 3],
                batch["history_weather"][:, -1, 1],
                batch["history_weather"][:, -1, 2],
            ],
            dim=-1,
        )
        environment = functional.l1_loss(
            output["environment_reconstruction"], environment_target
        )

    energy = zero
    energy_terms: list[torch.Tensor] = []
    if "energy_reconstruction" in output:
        energy_terms.append(
            functional.l1_loss(
                output["energy_reconstruction"], batch["history_energy"][:, -1]
            )
        )
    if "target_reconstruction" in output:
        energy_terms.append(
            functional.l1_loss(output["target_reconstruction"], batch["target_energy"])
        )
    if energy_terms:
        energy = torch.stack(energy_terms).mean()

    stability = zero
    if "mechanism_updates" in output:
        inactive = 1.0 - batch["intervention_mask"][:, None, :, None]
        denominator = inactive.sum().clamp_min(1.0) * output["mechanism_updates"].shape[-1]
        stability = (output["mechanism_updates"].abs() * inactive).sum() / denominator

    temporal = zero
    if prediction.shape[1] > 1:
        predicted_change = prediction[:, 1:] - prediction[:, :-1]
        target_change = batch["target_energy"][:, 1:] - batch["target_energy"][:, :-1]
        temporal = functional.mse_loss(predicted_change, target_change)

    regularization = zero
    if "latent" in output:
        regularization = output["latent"].pow(2).mean()

    total = (
        config.forecast_weight * forecast
        + config.dynamics_weight * dynamics
        + config.environment_weight * environment
        + config.energy_weight * energy
        + config.pair_weight * pair
        + config.stability_weight * stability
        + config.temporal_weight * temporal
        + config.regularization_weight * regularization
    )
    return {
        "total": total,
        "forecast": forecast,
        "dynamics": dynamics,
        "environment": environment,
        "energy": energy,
        "pair": pair,
        "stability": stability,
        "temporal": temporal,
        "regularization": regularization,
    }

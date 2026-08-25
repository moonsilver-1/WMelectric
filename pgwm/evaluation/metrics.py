from __future__ import annotations

import math

import torch


def _as_float(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def _r_squared(prediction: torch.Tensor, target: torch.Tensor) -> float:
    residual = (target - prediction).pow(2).sum()
    centered = (target - target.mean()).pow(2).sum()
    if _as_float(centered) <= 1e-12:
        return 0.0
    return _as_float(1.0 - residual / centered)


def compute_forecast_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    base_prediction: torch.Tensor | None = None,
    base_target: torch.Tensor | None = None,
    pair_valid: torch.Tensor | None = None,
) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    if prediction.ndim != 3:
        raise ValueError("forecast tensors must have shape [sample, horizon, variable]")
    error = prediction.float() - target.float()
    metrics = {
        "mae": _as_float(error.abs().mean()),
        "rmse": math.sqrt(_as_float(error.pow(2).mean())),
        "r2": _r_squared(prediction.float(), target.float()),
        "open_loop_mae": _as_float(error.abs().mean()),
    }

    if base_prediction is None or base_target is None:
        return metrics
    if base_prediction.shape != prediction.shape or base_target.shape != target.shape:
        raise ValueError("base forecasts must match prediction shape")
    valid = (
        torch.ones(prediction.shape[0], dtype=torch.bool, device=prediction.device)
        if pair_valid is None
        else pair_valid.to(device=prediction.device, dtype=torch.bool)
    )
    if not bool(valid.any()):
        return metrics
    predicted_effect = prediction[valid].float() - base_prediction[valid].float()
    target_effect = target[valid].float() - base_target[valid].float()
    metrics["intervention_effect_mae"] = _as_float(
        (predicted_effect - target_effect).abs().mean()
    )
    nonzero = target_effect.abs() > 1e-6
    if bool(nonzero.any()):
        metrics["intervention_direction_accuracy"] = _as_float(
            (torch.sign(predicted_effect[nonzero]) == torch.sign(target_effect[nonzero]))
            .float()
            .mean()
        )
    else:
        metrics["intervention_direction_accuracy"] = 1.0
    metrics["intervention_effect_r2"] = _r_squared(predicted_effect, target_effect)
    return metrics

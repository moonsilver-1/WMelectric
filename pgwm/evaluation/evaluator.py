from __future__ import annotations

import csv
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from pgwm.training.engine import move_batch_to_device

from .metrics import compute_forecast_metrics


ENERGY_NAMES = (
    "total_load_kw",
    "hvac_load_kw",
    "net_load_kw",
    "indoor_temperature_c",
)


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _denormalize(values: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return values.float() * batch["energy_std"].float()[:, None, :] + batch["energy_mean"].float()[:, None, :]


def evaluate_model(
    model: nn.Module,
    loader: Iterable[dict[str, Any]],
    *,
    device: torch.device,
    precision: str,
    output_dir: str | Path | None = None,
    split_name: str,
    limit_batches: int = 0,
) -> dict[str, Any]:
    model.eval()
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    base_predictions: list[torch.Tensor] = []
    base_targets: list[torch.Tensor] = []
    pair_valids: list[torch.Tensor] = []
    scene_ids: list[str] = []
    settings: list[str] = []
    intervention_types: list[str] = []
    window_starts: list[int] = []
    with torch.no_grad():
        for batch_index, raw_batch in enumerate(loader):
            if limit_batches and batch_index >= limit_batches:
                break
            batch = move_batch_to_device(raw_batch, device)
            with _autocast(device, precision):
                output = model(batch)
            physical_prediction = _denormalize(output["prediction"], batch)
            physical_target = batch["target_energy_raw"].float()
            if not bool(torch.isfinite(physical_prediction).all()) or not bool(
                torch.isfinite(physical_target).all()
            ):
                raise RuntimeError(
                    f"non-finite evaluation values in {split_name} batch {batch_index}"
                )
            predictions.append(physical_prediction.cpu())
            targets.append(physical_target.cpu())
            base_prediction = output.get("base_prediction", output["prediction"])
            base_predictions.append(_denormalize(base_prediction, batch).cpu())
            base_targets.append(batch["base_target_energy_raw"].float().cpu())
            pair_valids.append(batch["pair_valid"].bool().cpu())
            scene_ids.extend(raw_batch["scene_id"])
            settings.extend(raw_batch["evaluation_setting"])
            intervention_types.extend(raw_batch["intervention_type"])
            window_starts.extend(
                int(value)
                for value in raw_batch.get("window_start", [0] * len(raw_batch["scene_id"]))
            )
    if not predictions:
        raise RuntimeError(f"{split_name} evaluation loader produced no batches")
    prediction = torch.cat(predictions)
    target = torch.cat(targets)
    base_prediction = torch.cat(base_predictions)
    base_target = torch.cat(base_targets)
    pair_valid = torch.cat(pair_valids)
    result: dict[str, Any] = compute_forecast_metrics(
        prediction,
        target,
        base_prediction=base_prediction,
        base_target=base_target,
        pair_valid=pair_valid,
    )
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, setting in enumerate(settings):
        grouped_indices[setting].append(index)
    result["by_evaluation_setting"] = {
        setting: compute_forecast_metrics(
            prediction[indices],
            target[indices],
            base_prediction=base_prediction[indices],
            base_target=base_target[indices],
            pair_valid=pair_valid[indices],
        )
        for setting, indices in sorted(grouped_indices.items())
    }
    combination_indices = [
        index for index, name in enumerate(intervention_types) if name == "combination"
    ]
    if combination_indices:
        combination_error = (prediction[combination_indices] - target[combination_indices]).abs()
        result["worst_combination_mae"] = float(
            combination_error.reshape(len(combination_indices), -1).mean(dim=1).max()
        )

    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"{split_name}_metrics.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with (destination / f"{split_name}_predictions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "scene_id",
                    "evaluation_setting",
                    "window_start",
                    "horizon",
                    "variable",
                    "target",
                    "prediction",
                ]
            )
            exported_scenes: set[str] = set()
            for sample_index, scene_id in enumerate(scene_ids):
                if scene_id in exported_scenes:
                    continue
                exported_scenes.add(scene_id)
                for horizon_index in range(prediction.shape[1]):
                    for variable_index, variable in enumerate(ENERGY_NAMES):
                        writer.writerow(
                            [
                                scene_id,
                                settings[sample_index],
                                window_starts[sample_index],
                                horizon_index + 1,
                                variable,
                                float(target[sample_index, horizon_index, variable_index]),
                                float(prediction[sample_index, horizon_index, variable_index]),
                            ]
                        )
    return result

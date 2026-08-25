from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .schema import SceneRecord, load_manifest
from .transforms import load_image_views, standardize


ENERGY_COLUMNS = (
    "total_load_kw",
    "hvac_load_kw",
    "net_load_kw",
    "indoor_temperature_c",
)
WEATHER_COLUMNS = (
    "outdoor_temperature_c",
    "relative_humidity_pct",
    "solar_irradiance_wm2",
    "wind_speed_ms",
)
CONTROL_COLUMNS = (
    "hvac_cooling_setpoint_c",
    "hvac_heating_setpoint_c",
)
TRAJECTORY_COLUMNS = ENERGY_COLUMNS + WEATHER_COLUMNS + CONTROL_COLUMNS
CONTEXT_COLUMNS = (
    "footprint_length",
    "footprint_width",
    "height",
    "orientation",
    "wwr",
    "cooling_setpoint_c",
    "heating_setpoint_c",
)
SUPPORTED_VARIANTS = frozenset(
    {
        "default",
        "shared_dynamics",
        "no_pair_loss",
        "no_interaction",
        "no_image",
        "shuffled_image",
        "explicit_context",
        "per_area_normalization",
    }
)


@dataclass(frozen=True)
class WindowIndex:
    scene_id: str
    start: int


class WindowSequence:
    def __init__(
        self,
        scene_ids: list[str],
        cumulative_counts: list[int],
        *,
        stride: int,
        length: int,
    ) -> None:
        self.scene_ids = scene_ids
        self.cumulative_counts = cumulative_counts
        self.stride = stride
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> WindowIndex:
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        scene_position = bisect_right(self.cumulative_counts, index)
        previous_count = (
            self.cumulative_counts[scene_position - 1] if scene_position > 0 else 0
        )
        return WindowIndex(
            self.scene_ids[scene_position],
            (index - previous_count) * self.stride,
        )


def _stats_tensor(stats: dict[str, Any], group: str, field: str, width: int) -> torch.Tensor:
    try:
        values = stats[group][field]
    except KeyError as exc:
        raise ValueError(f"stats.json is missing {group}.{field}") from exc
    if len(values) != width:
        raise ValueError(f"stats.json {group}.{field} must contain {width} values")
    return torch.tensor(values, dtype=torch.float32)


class InterventionalEnergyDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        data_root: str | Path,
        *,
        split: str,
        evaluation_settings: Iterable[str] | None = None,
        history_length: int = 168,
        forecast_length: int = 24,
        stride: int = 24,
        data_fraction: float = 1.0,
        variant: str = "default",
        image_size: int = 224,
    ) -> None:
        if history_length <= 0 or forecast_length <= 0 or stride <= 0:
            raise ValueError("history_length, forecast_length, and stride must be positive")
        if not 0.0 < data_fraction <= 1.0:
            raise ValueError("data_fraction must be in (0, 1]")
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"unsupported dataset variant: {variant}")

        self.root = Path(data_root)
        self.split = split
        self.history_length = history_length
        self.forecast_length = forecast_length
        self.stride = stride
        self.variant = variant
        self.image_size = image_size

        selected_settings = set(evaluation_settings or [])
        records = [record for record in load_manifest(self.root / "manifest.jsonl") if record.split == split]
        if selected_settings:
            records = [
                record for record in records if record.evaluation_setting in selected_settings
            ]
        if not records:
            raise ValueError(f"no manifest records for split={split}")
        self.records = records
        self.records_by_scene = {record.scene_id: record for record in records}
        all_records = load_manifest(self.root / "manifest.jsonl")
        self.all_records_by_scene = {record.scene_id: record for record in all_records}

        stats = json.loads((self.root / "stats.json").read_text(encoding="utf-8"))
        energy_group = "per_area_energy" if variant == "per_area_normalization" else "energy"
        if energy_group not in stats and variant == "per_area_normalization":
            energy_group = "energy"
        self.energy_mean = _stats_tensor(stats, energy_group, "mean", len(ENERGY_COLUMNS))
        self.energy_std = _stats_tensor(stats, energy_group, "std", len(ENERGY_COLUMNS))
        self.weather_mean = _stats_tensor(stats, "weather", "mean", len(WEATHER_COLUMNS))
        self.weather_std = _stats_tensor(stats, "weather", "std", len(WEATHER_COLUMNS))
        self.control_mean = _stats_tensor(stats, "control", "mean", len(CONTROL_COLUMNS))
        self.control_std = _stats_tensor(stats, "control", "std", len(CONTROL_COLUMNS))

        window_scene_ids: list[str] = []
        cumulative_counts: list[int] = []
        total_windows = 0
        required_rows = history_length + forecast_length
        for record in records:
            row_count = record.trajectory_rows
            if row_count is None:
                row_count = len(self._load_trajectory(record.scene_id))
            if row_count < required_rows:
                continue
            scene_window_count = (row_count - required_rows) // stride + 1
            total_windows += scene_window_count
            window_scene_ids.append(record.scene_id)
            cumulative_counts.append(total_windows)
        if total_windows == 0:
            raise ValueError(
                f"no windows contain {history_length} history rows and {forecast_length} future rows"
            )
        keep_count = max(1, math.ceil(total_windows * data_fraction))
        self.windows = WindowSequence(
            window_scene_ids,
            cumulative_counts,
            stride=stride,
            length=keep_count,
        )

    @lru_cache(maxsize=64)
    def _load_trajectory(self, scene_id: str) -> np.ndarray:
        record = self.all_records_by_scene[scene_id]
        if record.trajectory_array_path:
            values = np.load(
                self.root / record.trajectory_array_path,
                allow_pickle=False,
            )
            if values.ndim != 2 or values.shape[1] != len(TRAJECTORY_COLUMNS):
                raise ValueError(
                    f"trajectory array {scene_id} must have shape [rows, {len(TRAJECTORY_COLUMNS)}]"
                )
            return values
        frame = pd.read_csv(self.root / record.trajectory_path)
        required = set(TRAJECTORY_COLUMNS)
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"trajectory {scene_id} is missing columns: {', '.join(missing)}")
        return frame.loc[:, TRAJECTORY_COLUMNS].to_numpy(dtype=np.float32)

    def _context_tensor(self, record: SceneRecord) -> torch.Tensor:
        values = [float(record.context.get(column, 0.0)) for column in CONTEXT_COLUMNS]
        length = float(record.context.get("footprint_length", 0.0))
        width = float(record.context.get("footprint_width", 0.0))
        area = float(record.context.get("building_area", length * width))
        return torch.tensor([*values, area], dtype=torch.float32)

    def _visual_record(self, record: SceneRecord) -> SceneRecord:
        if self.variant != "shuffled_image" or len(self.records) < 2:
            return record
        candidates = [candidate for candidate in self.records if candidate.building_id != record.building_id]
        if not candidates:
            return record
        digest = hashlib.sha1(record.scene_id.encode("utf-8")).digest()
        return candidates[int.from_bytes(digest[:4], "big") % len(candidates)]

    def _visual_inputs(self, record: SceneRecord) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.variant in {"no_image", "explicit_context"}:
            return (
                torch.zeros(384, dtype=torch.float32),
                torch.tensor(True),
                torch.zeros((3, 3, self.image_size, self.image_size), dtype=torch.float32),
            )
        visual_record = self._visual_record(record)
        if visual_record.visual_embedding_path:
            embedding = torch.load(
                self.root / visual_record.visual_embedding_path,
                map_location="cpu",
                weights_only=True,
            ).float()
            if embedding.ndim == 2:
                embedding = embedding.mean(dim=0)
            if embedding.shape != (384,):
                raise ValueError(
                    f"visual embedding for {visual_record.scene_id} must have shape (384,)"
                )
            return (
                embedding,
                torch.tensor(True),
                torch.zeros((3, 3, self.image_size, self.image_size), dtype=torch.float32),
            )
        images = load_image_views(
            [self.root / relative_path for relative_path in visual_record.image_paths],
            self.image_size,
        )
        return torch.zeros(384), torch.tensor(False), images

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.windows[index]
        record = self.records_by_scene[window.scene_id]
        trajectory = self._load_trajectory(record.scene_id)
        history_end = window.start + self.history_length
        future_end = history_end + self.forecast_length

        def values(rows: slice, columns: slice) -> torch.Tensor:
            return torch.from_numpy(np.array(trajectory[rows, columns], dtype=np.float32, copy=True))

        history_rows = slice(window.start, history_end)
        future_rows = slice(history_end, future_end)
        history_energy_raw = values(history_rows, slice(0, 4))
        target_energy_raw = values(future_rows, slice(0, 4))
        history_weather_raw = values(history_rows, slice(4, 8))
        future_weather_raw = values(future_rows, slice(4, 8))
        history_control_raw = values(history_rows, slice(8, 10))
        future_control_raw = values(future_rows, slice(8, 10))

        context = self._context_tensor(record)
        area = context[-1].clamp_min(1.0)
        if self.variant == "per_area_normalization":
            history_energy_raw[:, :3] = history_energy_raw[:, :3] / area
            target_energy_raw[:, :3] = target_energy_raw[:, :3] / area

        base_record = self.all_records_by_scene.get(record.base_scene_id, record)
        base_trajectory = self._load_trajectory(base_record.scene_id)

        def base_values(rows: slice, columns: slice) -> torch.Tensor:
            return torch.from_numpy(
                np.array(base_trajectory[rows, columns], dtype=np.float32, copy=True)
            )

        base_history_energy_raw = base_values(history_rows, slice(0, 4))
        base_target_raw = base_values(future_rows, slice(0, 4))
        base_history_weather_raw = base_values(history_rows, slice(4, 8))
        base_history_control_raw = base_values(history_rows, slice(8, 10))
        base_future_weather_raw = base_values(future_rows, slice(4, 8))
        base_future_control_raw = base_values(future_rows, slice(8, 10))
        base_context = self._context_tensor(base_record)
        if self.variant == "per_area_normalization":
            base_area = base_context[-1].clamp_min(1.0)
            base_history_energy_raw[:, :3] = base_history_energy_raw[:, :3] / base_area
            base_target_raw[:, :3] = base_target_raw[:, :3] / base_area

        visual_features, visual_features_valid, images = self._visual_inputs(record)
        base_visual_features, base_visual_features_valid, base_images = self._visual_inputs(base_record)
        return {
            "history_energy": standardize(history_energy_raw, self.energy_mean, self.energy_std),
            "history_weather": standardize(history_weather_raw, self.weather_mean, self.weather_std),
            "history_control": standardize(history_control_raw, self.control_mean, self.control_std),
            "future_weather": standardize(future_weather_raw, self.weather_mean, self.weather_std),
            "future_control": standardize(future_control_raw, self.control_mean, self.control_std),
            "target_energy": standardize(target_energy_raw, self.energy_mean, self.energy_std),
            "base_target_energy": standardize(base_target_raw, self.energy_mean, self.energy_std),
            "base_history_energy": standardize(
                base_history_energy_raw, self.energy_mean, self.energy_std
            ),
            "base_future_weather": standardize(
                base_future_weather_raw, self.weather_mean, self.weather_std
            ),
            "base_future_control": standardize(
                base_future_control_raw, self.control_mean, self.control_std
            ),
            "base_history_weather": standardize(
                base_history_weather_raw, self.weather_mean, self.weather_std
            ),
            "base_history_control": standardize(
                base_history_control_raw, self.control_mean, self.control_std
            ),
            "target_energy_raw": target_energy_raw,
            "base_target_energy_raw": base_target_raw,
            "energy_mean": self.energy_mean,
            "energy_std": self.energy_std,
            "context": context,
            "base_context": base_context,
            "visual_features": visual_features,
            "visual_features_valid": visual_features_valid,
            "images": images,
            "base_visual_features": base_visual_features,
            "base_visual_features_valid": base_visual_features_valid,
            "base_images": base_images,
            "intervention_mask": torch.tensor(record.intervention_mask, dtype=torch.float32),
            "pair_valid": torch.tensor(record.intervention_order > 0),
            "scene_id": record.scene_id,
            "building_id": record.building_id,
            "evaluation_setting": record.evaluation_setting,
            "intervention_type": record.intervention_type,
            "window_start": window.start,
        }


def collate_interventional_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    batch: dict[str, Any] = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        if isinstance(values[0], torch.Tensor):
            batch[key] = torch.stack(values)
        else:
            batch[key] = values
    return batch

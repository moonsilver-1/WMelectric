from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from pgwm.data.dataset import (
    CONTROL_COLUMNS,
    ENERGY_COLUMNS,
    TRAJECTORY_COLUMNS,
    WEATHER_COLUMNS,
)
from pgwm.data.validation import validate_dataset


@dataclass
class RunningMoments:
    width: int

    def __post_init__(self) -> None:
        self.count = 0
        self.total = np.zeros(self.width, dtype=np.float64)
        self.total_squared = np.zeros(self.width, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        if values.ndim != 2 or values.shape[1] != self.width:
            raise ValueError(f"statistics batch must have width {self.width}")
        finite = np.isfinite(values)
        if not bool(finite.all()):
            raise ValueError("training trajectories contain non-finite values")
        self.count += values.shape[0]
        self.total += values.sum(axis=0, dtype=np.float64)
        self.total_squared += np.square(values, dtype=np.float64).sum(axis=0, dtype=np.float64)

    def result(self) -> dict[str, list[float]]:
        if self.count == 0:
            raise ValueError("cannot calculate statistics from zero rows")
        mean = self.total / self.count
        variance = np.maximum(self.total_squared / self.count - np.square(mean), 1e-12)
        return {"mean": mean.tolist(), "std": np.sqrt(variance).tolist()}


def _load_plan(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _require_files(root: Path, records: list[dict[str, Any]]) -> None:
    missing: list[str] = []
    for record in records:
        for relative_path in (record["config_path"], record["trajectory_path"], *record["image_paths"]):
            if not (root / relative_path).is_file():
                missing.append(relative_path)
                if len(missing) == 20:
                    break
        if len(missing) == 20:
            break
    if missing:
        raise FileNotFoundError("dataset generation is incomplete: " + ", ".join(missing))


def _trajectory_rows(root: Path, record: dict[str, Any]) -> int:
    trajectory_path = root / record["trajectory_path"]
    metadata_path = trajectory_path.parent / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        rows = int(metadata.get("trajectory_rows", 0))
        if rows > 0:
            return rows
    with trajectory_path.open("r", encoding="utf-8") as handle:
        rows = sum(1 for _ in handle) - 1
    if rows <= 0:
        raise ValueError(f"trajectory contains no data rows: {record['trajectory_path']}")
    return rows


def _trajectory_array(root: Path, record: dict[str, Any], expected_rows: int) -> str:
    trajectory_path = root / record["trajectory_path"]
    array_path = trajectory_path.with_suffix(".npy")
    if array_path.is_file():
        values = np.load(array_path, mmap_mode="r", allow_pickle=False)
    else:
        frame = pd.read_csv(trajectory_path, usecols=list(TRAJECTORY_COLUMNS))
        values = frame.loc[:, TRAJECTORY_COLUMNS].to_numpy(dtype=np.float32)
        np.save(array_path, values, allow_pickle=False)
    if values.shape != (expected_rows, len(TRAJECTORY_COLUMNS)):
        raise ValueError(
            f"trajectory array has invalid shape for {record['scene_id']}: {values.shape}"
        )
    if not bool(np.isfinite(values).all()):
        raise ValueError(f"trajectory contains non-finite values: {record['scene_id']}")
    return array_path.relative_to(root).as_posix()


def _calculate_statistics(root: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    energy = RunningMoments(len(ENERGY_COLUMNS))
    per_area_energy = RunningMoments(len(ENERGY_COLUMNS))
    weather = RunningMoments(len(WEATHER_COLUMNS))
    control = RunningMoments(len(CONTROL_COLUMNS))
    columns = list(ENERGY_COLUMNS + WEATHER_COLUMNS + CONTROL_COLUMNS)
    for record in records:
        if record["split"] != "train":
            continue
        area = max(1.0, float(record["context"]["building_area"]))
        for chunk in pd.read_csv(root / record["trajectory_path"], usecols=columns, chunksize=4096):
            energy_values = chunk.loc[:, ENERGY_COLUMNS].to_numpy(dtype=np.float64)
            per_area_values = energy_values.copy()
            per_area_values[:, :3] /= area
            energy.update(energy_values)
            per_area_energy.update(per_area_values)
            weather.update(chunk.loc[:, WEATHER_COLUMNS].to_numpy(dtype=np.float64))
            control.update(chunk.loc[:, CONTROL_COLUMNS].to_numpy(dtype=np.float64))
    return {
        "energy": energy.result(),
        "per_area_energy": per_area_energy.result(),
        "weather": weather.result(),
        "control": control.result(),
        "source": "training_split_only",
    }


def build_manifest(
    data_root: str | Path,
    *,
    plan_path: str | Path | None = None,
    formal: bool = True,
) -> dict[str, Any]:
    root = Path(data_root)
    records = _load_plan(Path(plan_path) if plan_path else root / "scene_plan.jsonl")
    if not records:
        raise ValueError("scene plan is empty")
    _require_files(root, records)
    manifest_records: list[dict[str, Any]] = []
    for record in records:
        manifest_record = {
            key: record[key]
            for key in (
                "scene_id",
                "building_id",
                "split",
                "evaluation_setting",
                "trajectory_path",
                "image_paths",
                "base_scene_id",
                "intervention_type",
                "intervention_mask",
                "intervention_order",
                "context",
            )
        }
        trajectory_rows = _trajectory_rows(root, record)
        manifest_record["trajectory_rows"] = trajectory_rows
        manifest_record["trajectory_array_path"] = _trajectory_array(
            root, record, trajectory_rows
        )
        feature_path = Path("features") / f"{record['scene_id']}.pt"
        if (root / feature_path).is_file():
            manifest_record["visual_embedding_path"] = feature_path.as_posix()
        manifest_records.append(manifest_record)
    (root / "manifest.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in manifest_records),
        encoding="utf-8",
    )
    stats = _calculate_statistics(root, records)
    (root / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = validate_dataset(root, formal=formal).to_dict()
    summary.update(
        {
            "missing_trajectories": 0,
            "missing_images": 0,
            "visual_embedding_count": sum(
                "visual_embedding_path" in record for record in manifest_records
            ),
            "trajectory_array_count": sum(
                "trajectory_array_path" in record for record in manifest_records
            ),
        }
    )
    (root / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and audit the FIWM data manifest")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--allow-small-data", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = build_manifest(
        args.data_root, plan_path=args.plan, formal=not args.allow_small_data
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

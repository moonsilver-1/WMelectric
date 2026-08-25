from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALLOWED_SPLITS = frozenset({"train", "validation", "test"})
ALLOWED_EVALUATION_SETTINGS = frozenset(
    {"id", "cross_building", "cross_weather", "single_ood", "two_factor", "three_factor"}
)
ALLOWED_INTERVENTION_TYPES = frozenset(
    {"base", "context", "exogenous_trajectory", "driver", "combination"}
)


@dataclass(frozen=True)
class SceneRecord:
    scene_id: str
    building_id: str
    split: str
    evaluation_setting: str
    trajectory_path: str
    image_paths: tuple[str, str, str]
    base_scene_id: str
    intervention_type: str
    intervention_mask: tuple[bool, bool, bool]
    intervention_order: int
    context: dict[str, Any]
    visual_embedding_path: str | None = None
    trajectory_rows: int | None = None
    trajectory_array_path: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, line_number: int) -> "SceneRecord":
        required = {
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
        }
        missing = sorted(required.difference(raw))
        if missing:
            raise ValueError(f"manifest line {line_number} missing fields: {', '.join(missing)}")

        image_paths = tuple(str(path) for path in raw["image_paths"])
        if len(image_paths) != 3:
            raise ValueError(f"manifest line {line_number} must contain exactly 3 image paths")
        mask = tuple(bool(value) for value in raw["intervention_mask"])
        if len(mask) != 3:
            raise ValueError(f"manifest line {line_number} intervention_mask must have length 3")

        order = int(raw["intervention_order"])
        if order not in (0, 1, 2, 3):
            raise ValueError(f"manifest line {line_number} intervention_order must be 0, 1, 2, or 3")
        if sum(mask) != order:
            raise ValueError(f"manifest line {line_number} intervention_order does not match mask")
        split = str(raw["split"])
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"manifest line {line_number} has invalid split: {split}")
        setting = str(raw["evaluation_setting"])
        if setting not in ALLOWED_EVALUATION_SETTINGS:
            raise ValueError(f"manifest line {line_number} has invalid evaluation setting: {setting}")
        intervention_type = str(raw["intervention_type"])
        if intervention_type not in ALLOWED_INTERVENTION_TYPES:
            raise ValueError(
                f"manifest line {line_number} has invalid intervention type: {intervention_type}"
            )
        if not isinstance(raw["context"], dict):
            raise ValueError(f"manifest line {line_number} context must be an object")
        trajectory_rows = int(raw["trajectory_rows"]) if raw.get("trajectory_rows") else None
        if trajectory_rows is not None and trajectory_rows <= 0:
            raise ValueError(f"manifest line {line_number} trajectory_rows must be positive")

        return cls(
            scene_id=str(raw["scene_id"]),
            building_id=str(raw["building_id"]),
            split=split,
            evaluation_setting=setting,
            trajectory_path=str(raw["trajectory_path"]),
            image_paths=(image_paths[0], image_paths[1], image_paths[2]),
            base_scene_id=str(raw["base_scene_id"]),
            intervention_type=intervention_type,
            intervention_mask=(mask[0], mask[1], mask[2]),
            intervention_order=order,
            context=dict(raw["context"]),
            visual_embedding_path=(
                str(raw["visual_embedding_path"]) if raw.get("visual_embedding_path") else None
            ),
            trajectory_rows=trajectory_rows,
            trajectory_array_path=(
                str(raw["trajectory_array_path"])
                if raw.get("trajectory_array_path")
                else None
            ),
        )


@dataclass(frozen=True)
class DatasetSummary:
    scene_count: int
    building_counts: dict[str, int]
    intervention_order_counts: dict[int, int]
    evaluation_setting_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_count": self.scene_count,
            "building_counts": self.building_counts,
            "intervention_order_counts": {
                str(key): value for key, value in self.intervention_order_counts.items()
            },
            "evaluation_setting_counts": self.evaluation_setting_counts,
        }


def load_manifest(path: str | Path) -> list[SceneRecord]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest does not exist: {manifest_path}")

    records: list[SceneRecord] = []
    seen_scene_ids: set[str] = set()
    for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"manifest line {line_number} is not valid JSON: {exc.msg}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"manifest line {line_number} must be a JSON object")
        record = SceneRecord.from_dict(raw, line_number=line_number)
        if record.scene_id in seen_scene_ids:
            raise ValueError(f"duplicate scene_id in manifest: {record.scene_id}")
        seen_scene_ids.add(record.scene_id)
        records.append(record)

    if not records:
        raise ValueError(f"manifest is empty: {manifest_path}")
    return records

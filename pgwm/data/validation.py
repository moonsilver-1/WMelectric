from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .schema import DatasetSummary, SceneRecord, load_manifest


class DatasetValidationError(ValueError):
    """Raised when a dataset violates an ICML experiment contract."""


FORMAL_BUILDING_COUNTS = {"train": 1050, "validation": 225, "test": 225}
TRAIN_MASKS = {
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
}
EVALUATION_MASKS = {
    (first, second, third)
    for first in (False, True)
    for second in (False, True)
    for third in (False, True)
}


def _resolve_dataset_path(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise DatasetValidationError(f"dataset path escapes data root: {relative_path}") from exc
    return candidate


def _validate_files(root: Path, records: list[SceneRecord]) -> None:
    missing: list[str] = []
    for record in records:
        paths = [record.trajectory_path, *record.image_paths]
        if record.trajectory_array_path:
            paths.append(record.trajectory_array_path)
        if record.visual_embedding_path:
            paths.append(record.visual_embedding_path)
        for relative_path in paths:
            if not _resolve_dataset_path(root, relative_path).is_file():
                missing.append(relative_path)
                if len(missing) >= 10:
                    break
        if len(missing) >= 10:
            break
    if missing:
        raise DatasetValidationError(f"dataset is missing files: {', '.join(missing)}")


def _validate_building_splits(records: list[SceneRecord]) -> dict[str, set[str]]:
    building_splits: dict[str, set[str]] = defaultdict(set)
    split_buildings: dict[str, set[str]] = defaultdict(set)
    for record in records:
        building_splits[record.building_id].add(record.split)
        split_buildings[record.split].add(record.building_id)
    leaked = sorted(
        building_id for building_id, splits in building_splits.items() if len(splits) > 1
    )
    if leaked:
        raise DatasetValidationError(
            f"building leakage across splits: {', '.join(leaked[:10])}"
        )
    return split_buildings


def _validate_interventions(records: list[SceneRecord], *, formal: bool) -> None:
    training_combinations = [
        record.scene_id
        for record in records
        if record.split == "train" and record.intervention_order > 1
    ]
    if training_combinations:
        raise DatasetValidationError(
            "training split contains combination interventions: "
            + ", ".join(training_combinations[:10])
        )

    if not formal:
        return
    for split in ("validation", "test"):
        orders = {record.intervention_order for record in records if record.split == split}
        missing_orders = {2, 3}.difference(orders)
        if missing_orders:
            raise DatasetValidationError(
                f"{split} split is missing intervention orders: {sorted(missing_orders)}"
            )


def _validate_base_references(records: list[SceneRecord]) -> None:
    scene_ids = {record.scene_id for record in records}
    broken = [
        record.scene_id
        for record in records
        if record.intervention_order > 0 and record.base_scene_id not in scene_ids
    ]
    if broken:
        raise DatasetValidationError(
            "intervention scenes reference missing base scenes: " + ", ".join(broken[:10])
        )


def validate_intervention_coverage(records: list[SceneRecord]) -> None:
    grouped: dict[tuple[str, str], list[SceneRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.split, record.building_id)].append(record)
    failures: list[str] = []
    for (split, building_id), building_records in sorted(grouped.items()):
        expected = TRAIN_MASKS if split == "train" else EVALUATION_MASKS
        observed = {record.intervention_mask for record in building_records}
        row_counts = {record.trajectory_rows for record in building_records}
        aligned_rows = None not in row_counts and len(row_counts) == 1
        if (
            observed != expected
            or len(building_records) != len(expected)
            or not aligned_rows
        ):
            missing = sorted(expected.difference(observed))
            extra = sorted(observed.difference(expected))
            failures.append(
                f"{building_id}:{split}:records={len(building_records)}:"
                f"missing={missing}:extra={extra}:row_counts={sorted(str(value) for value in row_counts)}"
            )
            if len(failures) == 10:
                break
    if failures:
        raise DatasetValidationError(
            "formal intervention coverage is incomplete: " + ", ".join(failures)
        )


def validate_dataset(data_root: str | Path, *, formal: bool = True) -> DatasetSummary:
    root = Path(data_root)
    records = load_manifest(root / "manifest.jsonl")
    stats_path = root / "stats.json"
    if not stats_path.is_file():
        raise DatasetValidationError(f"stats.json does not exist under {root}")
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"stats.json is invalid: {exc.msg}") from exc
    if "energy" not in stats:
        raise DatasetValidationError("stats.json is missing energy statistics")

    _validate_files(root, records)
    split_buildings = _validate_building_splits(records)
    _validate_interventions(records, formal=formal)
    if formal:
        _validate_base_references(records)
        validate_intervention_coverage(records)

    building_counts = {
        split: len(split_buildings.get(split, set()))
        for split in ("train", "validation", "test")
    }
    if formal:
        for split, required_count in FORMAL_BUILDING_COUNTS.items():
            if building_counts[split] != required_count:
                raise DatasetValidationError(
                    f"{split} split has {building_counts[split]} buildings, requires exactly {required_count}"
                )
        if len(records) != 7800:
            raise DatasetValidationError(
                f"formal dataset has {len(records)} scenes, requires exactly 7800"
            )

    order_counts = dict(sorted(Counter(record.intervention_order for record in records).items()))
    setting_counts = dict(sorted(Counter(record.evaluation_setting for record in records).items()))
    return DatasetSummary(
        scene_count=len(records),
        building_counts=building_counts,
        intervention_order_counts=order_counts,
        evaluation_setting_counts=setting_counts,
    )

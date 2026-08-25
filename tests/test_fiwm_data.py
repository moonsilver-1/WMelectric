from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from pgwm.data.dataset import InterventionalEnergyDataset, collate_interventional_batch
from pgwm.data.schema import SceneRecord, load_manifest
from pgwm.data.validation import DatasetValidationError, validate_dataset


def _record(
    scene_id: str,
    building_id: str,
    split: str,
    order: int,
    mask: list[bool],
) -> dict:
    return {
        "scene_id": scene_id,
        "building_id": building_id,
        "split": split,
        "evaluation_setting": "id" if order < 2 else "two_factor",
        "trajectory_path": f"scenes/{scene_id}/trajectory.csv",
        "image_paths": [
            f"scenes/{scene_id}/views/top.png",
            f"scenes/{scene_id}/views/oblique_left.png",
            f"scenes/{scene_id}/views/oblique_right.png",
        ],
        "base_scene_id": scene_id if order == 0 else f"{building_id}_base",
        "intervention_type": "base" if order == 0 else "context",
        "intervention_mask": mask,
        "intervention_order": order,
        "context": {
            "footprint_length": 30.0,
            "footprint_width": 20.0,
            "height": 12.0,
            "orientation": 0.0,
            "wwr": 0.3,
            "cooling_setpoint_c": 24.0,
            "heating_setpoint_c": 20.0,
        },
    }


class ManifestContractTests(unittest.TestCase):
    def _write_dataset(self, root: Path, records: list[dict]) -> None:
        lines = []
        for record in records:
            trajectory = root / record["trajectory_path"]
            trajectory.parent.mkdir(parents=True, exist_ok=True)
            trajectory.write_text("scene_id,timestamp,total_load_kw\n", encoding="utf-8")
            for image_path in record["image_paths"]:
                image = root / image_path
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(b"image")
            lines.append(json.dumps(record))
        (root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (root / "stats.json").write_text(
            json.dumps({"energy": {"mean": [0, 0, 0, 0], "std": [1, 1, 1, 1]}}),
            encoding="utf-8",
        )

    def test_load_manifest_preserves_intervention_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            record = _record("scene_000001", "building_000001", "train", 1, [True, False, False])
            self._write_dataset(root, [record])

            loaded = load_manifest(root / "manifest.jsonl")

            self.assertEqual(loaded[0].scene_id, "scene_000001")
            self.assertEqual(loaded[0].building_id, "building_000001")
            self.assertEqual(loaded[0].intervention_mask, (True, False, False))
            self.assertEqual(loaded[0].intervention_order, 1)
            self.assertEqual(len(loaded[0].image_paths), 3)

    def test_validation_rejects_building_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            records = [
                _record("scene_000001", "building_000001", "train", 0, [False, False, False]),
                _record("scene_000002", "building_000001", "test", 0, [False, False, False]),
            ]
            self._write_dataset(root, records)

            with self.assertRaisesRegex(DatasetValidationError, "building leakage"):
                validate_dataset(root, formal=False)

    def test_validation_rejects_combinations_in_training(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            records = [
                _record("scene_000001", "building_000001", "train", 2, [True, True, False]),
            ]
            self._write_dataset(root, records)

            with self.assertRaisesRegex(DatasetValidationError, "training split contains"):
                validate_dataset(root, formal=False)

    def test_validation_counts_disjoint_buildings(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            records = [
                _record("scene_000001", "building_000001", "train", 0, [False, False, False]),
                _record("scene_000002", "building_000002", "validation", 2, [True, True, False]),
                _record("scene_000003", "building_000003", "test", 3, [True, True, True]),
            ]
            self._write_dataset(root, records)

            summary = validate_dataset(root, formal=False)

            self.assertEqual(summary.scene_count, 3)
            self.assertEqual(summary.building_counts, {"train": 1, "validation": 1, "test": 1})
            self.assertEqual(summary.intervention_order_counts, {0: 1, 2: 1, 3: 1})

    def test_formal_coverage_requires_every_mask_for_each_building(self) -> None:
        from pgwm.data.validation import validate_intervention_coverage

        records = [
            _record("scene_000001", "building_000001", "train", 0, [False, False, False]),
            _record("scene_000001_cf_001", "building_000001", "train", 1, [True, False, False]),
            _record("scene_000001_cf_002", "building_000001", "train", 1, [False, True, False]),
        ]
        for record in records:
            record["trajectory_rows"] = 8760
        loaded = [
            SceneRecord.from_dict(record, line_number=index + 1)
            for index, record in enumerate(records)
        ]

        with self.assertRaisesRegex(DatasetValidationError, "intervention coverage"):
            validate_intervention_coverage(loaded)

        driver = _record(
            "scene_000001_cf_003",
            "building_000001",
            "train",
            1,
            [False, False, True],
        )
        driver["trajectory_rows"] = 8760
        validate_intervention_coverage(
            [*loaded, SceneRecord.from_dict(driver, line_number=4)]
        )


class InterventionalDatasetTests(unittest.TestCase):
    def _write_trajectory(self, path: Path, scene_id: str, load_offset: float) -> None:
        rows = 20
        frame = pd.DataFrame(
            {
                "scene_id": [scene_id] * rows,
                "timestamp": pd.date_range("2001-01-01", periods=rows, freq="h"),
                "outdoor_temperature_c": [10.0 + index for index in range(rows)],
                "relative_humidity_pct": [50.0] * rows,
                "solar_irradiance_wm2": [100.0] * rows,
                "wind_speed_ms": [2.0] * rows,
                "total_load_kw": [load_offset + index for index in range(rows)],
                "hvac_load_kw": [load_offset + index * 0.5 for index in range(rows)],
                "pv_generation_kw": [0.0] * rows,
                "net_load_kw": [load_offset + index for index in range(rows)],
                "indoor_temperature_c": [22.0] * rows,
                "hvac_cooling_setpoint_c": [24.0] * rows,
                "hvac_heating_setpoint_c": [20.0] * rows,
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    def _build_dataset_root(self, root: Path) -> None:
        base = _record("scene_000001", "building_000001", "train", 0, [False, False, False])
        intervention = _record(
            "scene_000001_cf_001", "building_000001", "train", 1, [False, False, True]
        )
        intervention["base_scene_id"] = base["scene_id"]
        intervention["intervention_type"] = "driver"
        records = [base, intervention]

        for record, offset in zip(records, (10.0, 15.0), strict=True):
            trajectory = root / record["trajectory_path"]
            self._write_trajectory(trajectory, record["scene_id"], offset)
            array_path = trajectory.with_suffix(".npy")
            frame = pd.read_csv(trajectory)
            array_columns = [
                "total_load_kw",
                "hvac_load_kw",
                "net_load_kw",
                "indoor_temperature_c",
                "outdoor_temperature_c",
                "relative_humidity_pct",
                "solar_irradiance_wm2",
                "wind_speed_ms",
                "hvac_cooling_setpoint_c",
                "hvac_heating_setpoint_c",
            ]
            np.save(array_path, frame.loc[:, array_columns].to_numpy(dtype=np.float32))
            record["trajectory_array_path"] = array_path.relative_to(root).as_posix()
            for image_path in record["image_paths"]:
                image = root / image_path
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(b"unused because embeddings are precomputed")
            embedding_path = Path("scenes") / record["scene_id"] / "dinov2.pt"
            torch.save(torch.full((3, 384), offset), root / embedding_path)
            record["visual_embedding_path"] = embedding_path.as_posix()
            record["trajectory_rows"] = 20

        (root / "manifest.jsonl").write_text(
            "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
        )
        stats = {
            "energy": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
            "weather": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
            "control": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
        }
        (root / "stats.json").write_text(json.dumps(stats), encoding="utf-8")

    def test_window_contains_history_future_and_counterfactual_pair(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._build_dataset_root(root)
            dataset = InterventionalEnergyDataset(
                root,
                split="train",
                history_length=8,
                forecast_length=4,
                stride=8,
                variant="default",
            )

            intervention_index = next(
                index
                for index, window in enumerate(dataset.windows)
                if window.scene_id == "scene_000001_cf_001"
            )
            sample = dataset[intervention_index]

            self.assertEqual(tuple(sample["history_energy"].shape), (8, 4))
            self.assertEqual(tuple(sample["future_weather"].shape), (4, 4))
            self.assertEqual(tuple(sample["future_control"].shape), (4, 2))
            self.assertEqual(tuple(sample["target_energy"].shape), (4, 4))
            self.assertEqual(tuple(sample["base_target_energy"].shape), (4, 4))
            self.assertEqual(tuple(sample["base_history_energy"].shape), (8, 4))
            self.assertEqual(tuple(sample["base_future_weather"].shape), (4, 4))
            self.assertEqual(tuple(sample["base_future_control"].shape), (4, 2))
            self.assertEqual(tuple(sample["base_visual_features"].shape), (384,))
            self.assertEqual(tuple(sample["base_context"].shape), (8,))
            self.assertEqual(tuple(sample["visual_features"].shape), (384,))
            self.assertTrue(sample["pair_valid"].item())
            self.assertEqual(sample["intervention_mask"].tolist(), [0.0, 0.0, 1.0])
            self.assertAlmostEqual(
                (sample["target_energy"] - sample["base_target_energy"])[0, 0].item(),
                5.0,
            )

    def test_constructor_uses_manifest_row_counts_without_reading_every_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._build_dataset_root(root)

            with mock.patch(
                "pgwm.data.dataset.pd.read_csv",
                side_effect=AssertionError("constructor should not scan trajectories"),
            ):
                dataset = InterventionalEnergyDataset(
                    root,
                    split="train",
                    history_length=8,
                    forecast_length=4,
                    stride=8,
                    variant="default",
                )

            self.assertEqual(len(dataset), 4)

    def test_getitem_uses_binary_array_without_parsing_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._build_dataset_root(root)
            dataset = InterventionalEnergyDataset(
                root,
                split="train",
                history_length=8,
                forecast_length=4,
                stride=8,
                variant="default",
            )

            with mock.patch(
                "pgwm.data.dataset.pd.read_csv",
                side_effect=AssertionError("getitem should use trajectory.npy"),
            ):
                sample = dataset[0]

            self.assertEqual(tuple(sample["history_energy"].shape), (8, 4))

    def test_no_image_and_per_area_variants_change_observable_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._build_dataset_root(root)
            no_image = InterventionalEnergyDataset(
                root,
                split="train",
                history_length=8,
                forecast_length=4,
                stride=20,
                variant="no_image",
            )[0]
            per_area = InterventionalEnergyDataset(
                root,
                split="train",
                history_length=8,
                forecast_length=4,
                stride=20,
                variant="per_area_normalization",
            )[0]

            self.assertEqual(torch.count_nonzero(no_image["visual_features"]).item(), 0)
            self.assertAlmostEqual(per_area["history_energy"][0, 0].item(), 10.0 / 600.0)

    def test_collate_preserves_scene_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._build_dataset_root(root)
            dataset = InterventionalEnergyDataset(
                root,
                split="train",
                history_length=8,
                forecast_length=4,
                stride=20,
            )

            batch = collate_interventional_batch([dataset[0], dataset[1]])

            self.assertEqual(tuple(batch["history_energy"].shape), (2, 8, 4))
            self.assertEqual(len(batch["scene_id"]), 2)


if __name__ == "__main__":
    unittest.main()

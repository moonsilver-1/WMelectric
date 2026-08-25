from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml
import pandas as pd

from scripts.build_icml_manifest import build_manifest
from scripts.generate_icml_scenes import SplitCounts, generate_scene_plan
from src.idf_builder import build_idf_text
from src.scene_config import SceneConfig


class IcmlSceneGenerationTests(unittest.TestCase):
    def _weather_registry(self, root: Path) -> Path:
        registry = {
            "weather_registry": {
                "climate_a": {
                    "train": ["weather/train_a.epw"],
                    "validation": ["weather/validation_a.epw"],
                    "test": ["weather/test_a.epw"],
                },
                "climate_b": {
                    "train": ["weather/train_b.epw"],
                    "validation": ["weather/validation_b.epw"],
                    "test": ["weather/test_b.epw"],
                },
            }
        }
        path = root / "weather_registry.yaml"
        path.write_text(yaml.safe_dump(registry), encoding="utf-8")
        return path

    def test_protocol_generates_base_single_and_held_out_combinations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            plan = generate_scene_plan(
                root,
                weather_registry_path=self._weather_registry(root),
                counts=SplitCounts(train=2, validation=1, test=1),
                seed=17,
            )

            self.assertEqual(len(plan), 24)
            by_split = {
                split: [record for record in plan if record["split"] == split]
                for split in ("train", "validation", "test")
            }
            self.assertEqual(len(by_split["train"]), 8)
            self.assertEqual(len(by_split["validation"]), 8)
            self.assertEqual(len(by_split["test"]), 8)
            self.assertLessEqual(
                max(record["intervention_order"] for record in by_split["train"]), 1
            )
            for split in ("validation", "test"):
                orders = [record["intervention_order"] for record in by_split[split]]
                self.assertEqual(orders.count(2), 3)
                self.assertEqual(orders.count(3), 1)

    def test_buildings_never_cross_splits_and_each_intervention_changes_its_factor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            plan = generate_scene_plan(
                root,
                weather_registry_path=self._weather_registry(root),
                counts=SplitCounts(train=1, validation=1, test=1),
                seed=3,
            )
            building_splits: dict[str, set[str]] = {}
            for record in plan:
                building_splits.setdefault(record["building_id"], set()).add(record["split"])
            self.assertTrue(all(len(splits) == 1 for splits in building_splits.values()))

            records = [record for record in plan if record["split"] == "train"]
            configs = {
                record["intervention_order"]: None for record in records
            }
            base = next(record for record in records if record["intervention_order"] == 0)
            base_config = yaml.safe_load((root / base["config_path"]).read_text(encoding="utf-8"))
            for record in records:
                config = yaml.safe_load((root / record["config_path"]).read_text(encoding="utf-8"))
                mask = record["intervention_mask"]
                if mask == [True, False, False]:
                    self.assertNotEqual(config["building"]["wwr"], base_config["building"]["wwr"])
                    self.assertEqual(config["weather"], base_config["weather"])
                    self.assertEqual(config["hvac"], base_config["hvac"])
                elif mask == [False, True, False]:
                    self.assertEqual(config["building"], base_config["building"])
                    self.assertNotEqual(config["weather"]["weather_file"], base_config["weather"]["weather_file"])
                    self.assertEqual(config["hvac"], base_config["hvac"])
                elif mask == [False, False, True]:
                    self.assertEqual(config["building"], base_config["building"])
                    self.assertEqual(config["weather"], base_config["weather"])
                    self.assertNotEqual(
                        config["hvac"]["cooling_setpoint_c"],
                        base_config["hvac"]["cooling_setpoint_c"],
                    )

            lines = (root / "scene_plan.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), len(plan))
            self.assertEqual(json.loads(lines[0])["scene_id"], plan[0]["scene_id"])

    def test_manifest_uses_training_only_statistics_and_audits_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            plan = generate_scene_plan(
                root,
                weather_registry_path=self._weather_registry(root),
                counts=SplitCounts(train=1, validation=1, test=1),
                seed=11,
            )
            columns = {
                "total_load_kw": [1.0, 3.0],
                "hvac_load_kw": [2.0, 4.0],
                "net_load_kw": [1.0, 3.0],
                "indoor_temperature_c": [20.0, 22.0],
                "outdoor_temperature_c": [10.0, 12.0],
                "relative_humidity_pct": [40.0, 50.0],
                "solar_irradiance_wm2": [0.0, 100.0],
                "wind_speed_ms": [1.0, 2.0],
                "hvac_cooling_setpoint_c": [24.0, 24.0],
                "hvac_heating_setpoint_c": [20.0, 20.0],
            }
            for record in plan:
                trajectory = root / record["trajectory_path"]
                trajectory.parent.mkdir(parents=True, exist_ok=True)
                frame = pd.DataFrame(columns)
                if record["split"] != "train":
                    frame.loc[:, "total_load_kw"] = 1000.0
                frame.to_csv(trajectory, index=False)
                for relative_path in record["image_paths"]:
                    image = root / relative_path
                    image.parent.mkdir(parents=True, exist_ok=True)
                    image.write_bytes(b"png")

            summary = build_manifest(root, formal=False)
            stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))
            manifest = [
                json.loads(line)
                for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(summary["scene_count"], 20)
            self.assertEqual(stats["energy"]["mean"][0], 2.0)
            self.assertEqual(summary["building_counts"], {"train": 1, "validation": 1, "test": 1})
            self.assertTrue(all(record["trajectory_rows"] == 2 for record in manifest))
            self.assertTrue(
                all((root / record["trajectory_array_path"]).is_file() for record in manifest)
            )

    def test_energyplus_zone_uses_scene_height_and_floor_area(self) -> None:
        config = SceneConfig(
            scene_id="scene_000001",
            building={
                "footprint_length": 20.0,
                "footprint_width": 10.0,
                "height": 7.5,
            },
        )

        text = build_idf_text(config)

        self.assertRegex(text, r"7\.5000,\s+!- Ceiling Height")
        self.assertRegex(text, r"200\.00;\s+!- Floor Area")

    def test_energyplus_window_geometry_matches_requested_wwr(self) -> None:
        from src.idf_builder import _window_dimensions

        window_width, window_height = _window_dimensions(
            wall_width=20.0, wall_height=10.0, wwr=0.25
        )

        self.assertAlmostEqual(window_width * window_height, 20.0 * 10.0 * 0.25)
        self.assertLess(window_width, 20.0)
        self.assertLess(window_height, 10.0)

    def test_energyplus_executable_supports_linux_and_windows_names(self) -> None:
        from src.run_energyplus import resolve_energyplus_executable

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            linux_executable = root / "energyplus"
            linux_executable.write_bytes(b"")
            self.assertEqual(resolve_energyplus_executable(root), linux_executable)
            linux_executable.unlink()
            windows_executable = root / "energyplus.exe"
            windows_executable.write_bytes(b"")
            self.assertEqual(resolve_energyplus_executable(root), windows_executable)


if __name__ == "__main__":
    unittest.main()

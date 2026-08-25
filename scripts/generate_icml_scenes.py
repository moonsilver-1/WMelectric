from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.scene_config import Building, HVAC, Occupancy, PV, SceneConfig, Weather


INTERVENTION_MASKS: tuple[tuple[bool, bool, bool], ...] = (
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (True, True, True),
)


@dataclass(frozen=True)
class SplitCounts:
    train: int = 1050
    validation: int = 225
    test: int = 225

    @property
    def total(self) -> int:
        return self.train + self.validation + self.test


def _load_weather_registry(path: Path) -> dict[str, list[tuple[str, str]]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    registry = raw.get("weather_registry", {}) if isinstance(raw, dict) else {}
    choices: dict[str, list[tuple[str, str]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for climate_zone, split_entries in registry.items():
        for split in choices:
            for weather_file in split_entries.get(split, []):
                item = (str(climate_zone), str(weather_file))
                if item not in choices[split]:
                    choices[split].append(item)
    for split, entries in choices.items():
        distinct_files = {weather_file for _, weather_file in entries}
        if len(distinct_files) < 2:
            raise ValueError(f"weather registry requires at least 2 distinct {split} files")
    return choices


def _latin_hypercube(count: int, dimensions: int, rng: np.random.Generator) -> np.ndarray:
    if count <= 0:
        return np.empty((0, dimensions), dtype=np.float64)
    samples = np.empty((count, dimensions), dtype=np.float64)
    for dimension in range(dimensions):
        permutation = rng.permutation(count)
        samples[:, dimension] = (permutation + rng.random(count)) / count
    return samples


def _scale(value: float, lower: float, upper: float) -> float:
    return float(lower + value * (upper - lower))


def _split_for_index(index: int, counts: SplitCounts) -> str:
    if index < counts.train:
        return "train"
    if index < counts.train + counts.validation:
        return "validation"
    return "test"


def _alternate_weather(
    choices: list[tuple[str, str]], current_file: str, offset: int
) -> tuple[str, str]:
    for step in range(1, len(choices) + 1):
        candidate = choices[(offset + step) % len(choices)]
        if candidate[1] != current_file:
            return candidate
    raise ValueError("weather intervention cannot reuse the base weather file")


def _evaluation_setting(split: str, mask: tuple[bool, bool, bool]) -> str:
    order = sum(mask)
    if split == "train":
        return "id"
    if order == 0 or mask == (True, False, False):
        return "cross_building"
    if mask == (False, True, False):
        return "cross_weather"
    if mask == (False, False, True):
        return "single_ood"
    if order == 2:
        return "two_factor"
    return "three_factor"


def _intervention_type(mask: tuple[bool, bool, bool]) -> str:
    if sum(mask) > 1:
        return "combination"
    names = ("context", "exogenous_trajectory", "driver")
    return next((name for name, active in zip(names, mask) if active), "base")


def _context(config: SceneConfig) -> dict[str, float]:
    building = config.building
    return {
        "footprint_length": building.footprint_length,
        "footprint_width": building.footprint_width,
        "height": building.height,
        "orientation": building.orientation,
        "wwr": building.wwr,
        "cooling_setpoint_c": config.hvac.cooling_setpoint_c,
        "heating_setpoint_c": config.hvac.heating_setpoint_c,
        "building_area": building.footprint_area,
    }


def generate_scene_plan(
    output_root: str | Path,
    *,
    weather_registry_path: str | Path,
    counts: SplitCounts = SplitCounts(),
    seed: int = 2027,
    check_weather_files: bool = False,
) -> list[dict[str, Any]]:
    if min(counts.train, counts.validation, counts.test) <= 0:
        raise ValueError("all building split counts must be positive")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    weather_choices = _load_weather_registry(Path(weather_registry_path))
    if check_weather_files:
        missing_weather = sorted(
            {
                weather_file
                for entries in weather_choices.values()
                for _, weather_file in entries
                if not Path(weather_file).is_file()
            }
        )
        if missing_weather:
            raise FileNotFoundError(
                "weather registry contains missing EPW files: "
                + ", ".join(missing_weather)
            )
    if counts == SplitCounts():
        required_weather_counts = {"train": 4, "validation": 2, "test": 2}
        for split, required_count in required_weather_counts.items():
            distinct_files = {weather_file for _, weather_file in weather_choices[split]}
            if len(distinct_files) != required_count:
                raise ValueError(
                    f"formal protocol requires exactly {required_count} distinct {split} weather files"
                )
        split_files = {
            split: {weather_file for _, weather_file in entries}
            for split, entries in weather_choices.items()
        }
        if (
            split_files["train"] & split_files["validation"]
            or split_files["train"] & split_files["test"]
            or split_files["validation"] & split_files["test"]
        ):
            raise ValueError("formal weather files must be disjoint across splits")
    rng = np.random.default_rng(seed)
    samples = _latin_hypercube(counts.total, 7, rng)
    plan: list[dict[str, Any]] = []

    for building_index in range(counts.total):
        number = building_index + 1
        split = _split_for_index(building_index, counts)
        building_id = f"building_{number:06d}"
        base_scene_id = f"scene_{number:06d}"
        sample = samples[building_index]
        choices = weather_choices[split]
        weather_offset = building_index % len(choices)
        climate_zone, weather_file = choices[weather_offset]
        heating_setpoint = round(_scale(sample[6], 18.0, 21.0), 3)
        cooling_setpoint = round(max(heating_setpoint + 2.0, _scale(sample[5], 23.0, 26.0)), 3)
        base = SceneConfig(
            scene_id=base_scene_id,
            building=Building(
                building_type="office",
                footprint_length=round(_scale(sample[0], 15.0, 60.0), 3),
                footprint_width=round(_scale(sample[1], 10.0, 40.0), 3),
                height=round(_scale(sample[2], 3.0, 30.0), 3),
                orientation=round(_scale(sample[3], 0.0, 359.9), 3),
                wwr=round(_scale(sample[4], 0.2, 0.5), 3),
                roof_type="flat",
                envelope_type="standard",
            ),
            pv=PV(capacity_kw=0.0, layout="none"),
            hvac=HVAC(
                hvac_type="ideal_loads",
                cooling_setpoint_c=cooling_setpoint,
                heating_setpoint_c=heating_setpoint,
            ),
            weather=Weather(
                climate_zone=climate_zone,
                weather_year="TMY3",
                weather_file=weather_file,
            ),
            occupancy=Occupancy(profile="office_default"),
        )
        alternate_climate, alternate_weather = _alternate_weather(
            choices, weather_file, weather_offset
        )
        context_shift = 0.08 if split == "train" else 0.15
        context_wwr = round(
            min(
                0.7,
                max(
                    0.1,
                    base.building.wwr
                    + (context_shift if building_index % 2 == 0 else -context_shift),
                ),
            ),
            3,
        )
        driver_shift = 1.0 if split == "train" else 3.0
        driver_cooling = round(
            min(29.0, base.hvac.cooling_setpoint_c + driver_shift),
            3,
        )
        masks = INTERVENTION_MASKS[:4] if split == "train" else INTERVENTION_MASKS
        for intervention_index, mask in enumerate(masks):
            scene_id = base_scene_id if intervention_index == 0 else f"{base_scene_id}_cf_{intervention_index:03d}"
            changes: dict[str, Any] = {"scene_id": scene_id}
            if mask[0]:
                changes["building.wwr"] = context_wwr
            if mask[1]:
                changes["weather.climate_zone"] = alternate_climate
                changes["weather.weather_file"] = alternate_weather
            if mask[2]:
                changes["hvac.cooling_setpoint_c"] = driver_cooling
            config = base.copy_with(**changes)
            relative_scene_dir = Path("scenes") / scene_id
            relative_config_path = relative_scene_dir / "config.yaml"
            config.save(root / relative_config_path)
            relative_render_config_path = relative_scene_dir / "config.json"
            (root / relative_render_config_path).write_text(
                json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            record = {
                "scene_id": scene_id,
                "building_id": building_id,
                "split": split,
                "evaluation_setting": _evaluation_setting(split, mask),
                "config_path": relative_config_path.as_posix(),
                "render_config_path": relative_render_config_path.as_posix(),
                "trajectory_path": (relative_scene_dir / "trajectory.csv").as_posix(),
                "image_paths": [
                    (relative_scene_dir / "views" / name).as_posix()
                    for name in ("top.png", "oblique_left.png", "oblique_right.png")
                ],
                "base_scene_id": base_scene_id,
                "intervention_type": _intervention_type(mask),
                "intervention_mask": list(mask),
                "intervention_order": sum(mask),
                "context": _context(config),
            }
            plan.append(record)

    plan_path = root / "scene_plan.jsonl"
    plan_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in plan),
        encoding="utf-8",
    )
    metadata = {
        "seed": seed,
        "building_counts": asdict(counts),
        "building_count": counts.total,
        "scene_count": len(plan),
        "train_scene_count": counts.train * 4,
        "validation_scene_count": counts.validation * 8,
        "test_scene_count": counts.test * 8,
    }
    (root / "generation_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the formal FIWM scene protocol")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--weather-registry", type=Path, default=Path("configs/weather_registry.yaml"))
    parser.add_argument("--train-buildings", type=int, default=1050)
    parser.add_argument("--validation-buildings", type=int, default=225)
    parser.add_argument("--test-buildings", type=int, default=225)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--skip-weather-check", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = generate_scene_plan(
        args.output_root,
        weather_registry_path=args.weather_registry,
        counts=SplitCounts(args.train_buildings, args.validation_buildings, args.test_buildings),
        seed=args.seed,
        check_weather_files=not args.skip_weather_check,
    )
    print(json.dumps({"scene_count": len(plan), "output_root": str(args.output_root)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

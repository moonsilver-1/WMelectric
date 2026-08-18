"""SceneConfig: unified scene parameter interface for PGWM-v2.1.

One SceneConfig instance drives every downstream adapter (EnergyPlus now,
Blender / OpenDSS later).  Geometric fields are deliberately independent of
any simulator so the same values can be reused for rendering and grid
modelling without translation.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCENE_ID_PATTERN = re.compile(r"^scene_\d{6}(_cf_\d{3})?$")

BUILDING_TYPES = ("office", "residential", "industrial")
ROOF_TYPES = ("flat", "gable", "hip")
HVAC_TYPES = ("ideal_loads",)


@dataclass
class Building:
    building_type: str = "office"
    footprint_length: float = 30.0  # m
    footprint_width: float = 20.0  # m
    height: float = 12.0  # m
    orientation: float = 0.0  # degrees clockwise from North
    wwr: float = 0.30  # window-to-wall ratio, (0, 1)
    roof_type: str = "flat"
    envelope_type: str = "standard"

    def validate(self) -> None:
        if self.building_type not in BUILDING_TYPES:
            raise ValueError(f"building_type must be one of {BUILDING_TYPES}")
        if self.roof_type not in ROOF_TYPES:
            raise ValueError(f"roof_type must be one of {ROOF_TYPES}")
        for name in ("footprint_length", "footprint_width", "height"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.wwr < 1.0:
            raise ValueError(f"wwr must be in (0, 1), got {self.wwr}")
        if not 0.0 <= self.orientation < 360.0:
            raise ValueError(f"orientation must be in [0, 360), got {self.orientation}")

    @property
    def footprint_area(self) -> float:
        return self.footprint_length * self.footprint_width


@dataclass
class PV:
    capacity_kw: float = 0.0
    layout: str = "none"

    def validate(self) -> None:
        if self.capacity_kw < 0:
            raise ValueError("capacity_kw must be >= 0")


@dataclass
class HVAC:
    hvac_type: str = "ideal_loads"
    cooling_setpoint_c: float = 24.0
    heating_setpoint_c: float = 20.0

    def validate(self) -> None:
        if self.hvac_type not in HVAC_TYPES:
            raise ValueError(f"hvac_type must be one of {HVAC_TYPES}")
        if not self.heating_setpoint_c < self.cooling_setpoint_c:
            raise ValueError("heating setpoint must be below cooling setpoint")


@dataclass
class Weather:
    climate_zone: str = "climate_01"
    weather_year: str = "year_01"
    weather_file: str = "weather/example.epw"

    def validate(self) -> None:
        if not self.weather_file:
            raise ValueError("weather_file must not be empty")


@dataclass
class Occupancy:
    profile: str = "office_default"


@dataclass
class SceneConfig:
    scene_id: str
    building: Building = field(default_factory=Building)
    pv: PV = field(default_factory=PV)
    hvac: HVAC = field(default_factory=HVAC)
    weather: Weather = field(default_factory=Weather)
    occupancy: Occupancy = field(default_factory=Occupancy)

    def __post_init__(self) -> None:
        if not SCENE_ID_PATTERN.match(self.scene_id):
            raise ValueError(
                f"scene_id must match scene_XXXXXX[ _cf_XXX ], got {self.scene_id!r}"
            )
        if isinstance(self.building, dict):
            self.building = Building(**self.building)
        if isinstance(self.pv, dict):
            self.pv = PV(**self.pv)
        if isinstance(self.hvac, dict):
            self.hvac = HVAC(**self.hvac)
        if isinstance(self.weather, dict):
            self.weather = Weather(**self.weather)
        if isinstance(self.occupancy, dict):
            self.occupancy = Occupancy(**self.occupancy)
        self.validate()

    def validate(self) -> None:
        self.building.validate()
        self.pv.validate()
        self.hvac.validate()
        self.weather.validate()

    # ------------------------------------------------------------------ IO
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SceneConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    # --------------------------------------------------------------- helpers
    def copy_with(self, **changes: Any) -> "SceneConfig":
        """Deep copy the config applying nested changes.

        Nested fields are addressed with dotted keys, e.g.
        ``copy_with(**{"building.wwr": 0.5, "scene_id": "scene_000002"})``.
        Counterfactual scenes should use a ``_cf_NNN`` suffix in scene_id.
        """
        data = copy.deepcopy(self.to_dict())
        for key, value in changes.items():
            parts = key.split(".")
            node = data
            for p in parts[:-1]:
                node = node[p]
            node[parts[-1]] = value
        return SceneConfig(**data)

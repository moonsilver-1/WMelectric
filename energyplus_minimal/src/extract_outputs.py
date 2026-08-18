"""Convert EnergyPlus raw output (eplusout.csv) into the PGWM trajectory.

Output: outputs/<scene_id>/trajectory.csv with one row per hour:

    scene_id, timestamp,
    outdoor_temperature_c, relative_humidity_pct, solar_irradiance_wm2, wind_speed_ms,
    total_load_kw, hvac_load_kw, pv_generation_kw, net_load_kw, indoor_temperature_c,
    hvac_cooling_setpoint_c, hvac_heating_setpoint_c

All values keep their true physical units (kW, C, W/m2, m/s) — no
normalisation happens at the data layer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .scene_config import SceneConfig

COL_MAP = {
    "total_load_kw": "Facility Total Purchased Electric Energy [J](Hourly)",
    "hvac_load_kw": "Zone Ideal Loads Supply Air Sensible Cooling Energy [J](Hourly)",
    "indoor_temperature_c": "ZONE MEAN AIR TEMP",
    "outdoor_temperature_c": "Site Outdoor Air Drybulb Temperature [C](Hourly)",
    "relative_humidity_pct": "Site Outdoor Air Relative Humidity [%](Hourly)",
    "wind_speed_ms": "Site Wind Speed [m/s](Hourly)",
}

TRAJECTORY_COLUMNS = [
    "scene_id", "timestamp",
    "outdoor_temperature_c", "relative_humidity_pct",
    "solar_irradiance_wm2", "wind_speed_ms",
    "total_load_kw", "hvac_load_kw", "pv_generation_kw",
    "net_load_kw", "indoor_temperature_c",
    "hvac_cooling_setpoint_c", "hvac_heating_setpoint_c",
]


def _find(df: pd.DataFrame, needle: str) -> str:
    hits = [c for c in df.columns if needle.lower() in c.lower()]
    if not hits:
        raise KeyError(f"no output column matching {needle!r}")
    return hits[0]


def extract_scene(scene_dir: Path) -> Path:
    cfg = SceneConfig.load(scene_dir / "config.yaml")
    raw = pd.read_csv(scene_dir / "eplusout.csv")

    out = pd.DataFrame()
    out["outdoor_temperature_c"] = raw[_find(raw, "Site Outdoor Air Drybulb Temperature")].astype(float)
    out["relative_humidity_pct"] = raw[_find(raw, "Site Outdoor Air Relative Humidity")].astype(float)
    out["wind_speed_ms"] = raw[_find(raw, "Site Wind Speed")].astype(float)

    direct = raw[_find(raw, "Site Direct Solar Radiation Rate per Area")].astype(float)
    diffuse = raw[_find(raw, "Site Diffuse Solar Radiation Rate per Area")].astype(float)
    out["solar_irradiance_wm2"] = direct + diffuse

    out["indoor_temperature_c"] = raw[_find(raw, "Zone Mean Air Temperature")].astype(float)

    # Energy and load columns arrive as hourly *energy* in J -> convert to kW.
    elec_j = raw[_find(raw, "Electricity:Facility")].astype(float)
    dcool_j = raw[_find(raw, "DistrictCooling:Facility")].astype(float)
    dheat_j = raw[_find(raw, "DistrictHeatingWater:Facility")].astype(float)

    # Total building load = electricity + district cooling + district heating
    # (ideal loads purchase chilled/hot water, which the electric meter misses).
    out["total_load_kw"] = (elec_j + dcool_j + dheat_j) / 3.6e6
    # HVAC = district cooling + district heating energy delivered this hour.
    out["hvac_load_kw"] = (dcool_j + dheat_j) / 3.6e6

    out["pv_generation_kw"] = 0.0  # Step 2A: no PV yet
    out["net_load_kw"] = out["total_load_kw"] - out["pv_generation_kw"]

    out["hvac_cooling_setpoint_c"] = cfg.hvac.cooling_setpoint_c
    out["hvac_heating_setpoint_c"] = cfg.hvac.heating_setpoint_c

    # Timestamps: EnergyPlus " 01/01  24:00:00" style (no year, hour 1-24).
    # Normalise 24:00 -> next-day 00:00, then attach a fixed TMY year.
    dt = raw["Date/Time"].astype(str).str.strip()
    rolled = dt.str.replace("24:00:00", "00:00:00")
    timestamps = pd.to_datetime("2001 " + rolled, format="%Y %m/%d %H:%M:%S")
    timestamps = timestamps + pd.to_timedelta(
        dt.str.contains("24:00:00").astype(int), unit="h") * 24
    out.insert(0, "scene_id", cfg.scene_id)
    out.insert(1, "timestamp", timestamps)

    out = out[TRAJECTORY_COLUMNS]
    traj_path = scene_dir / "trajectory.csv"
    out.to_csv(traj_path, index=False)

    rows = len(out)
    meta_path = scene_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["trajectory_rows"] = rows
    meta["trajectory_path"] = str(traj_path)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return traj_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True,
                    help="outputs/<scene_id> containing eplusout.csv + config.yaml")
    args = ap.parse_args()
    path = extract_scene(Path(args.scene_dir))
    print(f"trajectory written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

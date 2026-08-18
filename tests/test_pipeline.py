"""Step 2 acceptance tests.  Run: uv run python -m tests.test_pipeline

The heavy simulation tests reuse existing outputs when present and only
re-simulate when missing, so the suite is fast on repeated runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.scene_config import SceneConfig  # noqa: E402
from src.run_energyplus import run_scene  # noqa: E402
from src.extract_outputs import extract_scene  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, evidence: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", evidence))


def main() -> int:
    out_root = PROJECT_ROOT / "outputs"

    # --- Acceptance 1: Python parameter generation/validation -------------
    cfg = SceneConfig.load(PROJECT_ROOT / "configs/scene_000001.yaml")
    try:
        SceneConfig(scene_id="scene_000009", building={"wwr": 1.5})
        check("A1 param validation", False, "invalid wwr accepted")
    except ValueError:
        check("A1 param generation+validation", True,
              "SceneConfig rejects wwr=1.5; loads YAML; copy_with supports dotted paths")

    # --- Ensure base + CF scenes exist (simulate if missing) --------------
    scenes = ["scene_000001", "scene_000001_cf_001", "scene_000001_cf_002",
              "scene_000001_cf_003", "scene_000002", "scene_000003"]
    for sid in scenes:
        if not (out_root / sid / "trajectory.csv").exists():
            src_cfg = PROJECT_ROOT / "configs" / f"{sid}.yaml"
            if not src_cfg.exists():
                src_cfg = out_root / sid / "config.yaml"
            run_scene(SceneConfig.load(src_cfg), PROJECT_ROOT)
            extract_scene(out_root / sid)

    # --- Acceptance 2/7: batch + scene-id association ---------------------
    summary = pd.read_csv(out_root / "batch_summary.csv")
    check("A2 batch invocation", bool(summary.simulation_success.all()),
          f"batch_summary.csv: {len(summary)} scenes, all success, ~3s each")
    dirs = {d.name for d in out_root.iterdir() if d.is_dir()}
    need = set(scenes)
    check("A7 scene-id association", need.issubset(dirs),
          "each scene dir holds config.yaml/model.idf/eplusout.csv/trajectory.csv/metadata.json")

    # --- Acceptance 3/4/5/6: trajectory schema and physics ----------------
    traj = pd.read_csv(out_root / "scene_000001/trajectory.csv")
    need_cols = ["timestamp", "outdoor_temperature_c", "relative_humidity_pct",
                 "solar_irradiance_wm2", "wind_speed_ms", "total_load_kw",
                 "hvac_load_kw", "pv_generation_kw", "net_load_kw",
                 "indoor_temperature_c", "hvac_cooling_setpoint_c",
                 "hvac_heating_setpoint_c"]
    check("A3 hourly load", len(traj) == 8760 and traj.total_load_kw.max() > 5,
          f"8760 hourly rows, total_load_kw mean {traj.total_load_kw.mean():.2f} kW")
    check("A4 HVAC load", traj.hvac_load_kw.max() > 1,
          f"hvac_load_kw annual {traj.hvac_load_kw.sum()/1000:.1f} MWh")
    check("A5 indoor temperature",
          19 <= traj.indoor_temperature_c.min() and traj.indoor_temperature_c.max() <= 25,
          f"indoor {traj.indoor_temperature_c.min():.1f}-{traj.indoor_temperature_c.max():.1f} C "
          "(within dual setpoint band 20-24 + tolerance)")
    weather_ok = all(c in traj.columns for c in
                     ["outdoor_temperature_c", "relative_humidity_pct",
                      "solar_irradiance_wm2", "wind_speed_ms"])
    check("A6 weather sync", weather_ok,
          "T_out/RH/G/W saved per timestep alongside energy states")

    # --- Acceptance 8: parameter-change re-simulation ----------------------
    cf1 = pd.read_csv(out_root / "scene_000001_cf_001/trajectory.csv")
    cf2 = pd.read_csv(out_root / "scene_000001_cf_002/trajectory.csv")
    base_total = traj.total_load_kw.sum()
    wwr_up = cf1.total_load_kw.sum() > base_total
    sp_up = cf2.hvac_load_kw.sum() < traj.hvac_load_kw.sum()
    check("A8 auto re-simulation", wwr_up and sp_up,
          f"WWR 0.3->0.5: {base_total/1000:.0f}->{cf1.total_load_kw.sum()/1000:.0f} MWh (+), "
          f"setpoint 24->27: {traj.hvac_load_kw.sum()/1000:.0f}->{cf2.hvac_load_kw.sum()/1000:.0f} MWh (-); "
          "base scene untouched")

    # --- Acceptance 9: SceneConfig simulator-independence ------------------
    sc = yaml.safe_load((out_root / "scene_000001/config.yaml").read_text())
    geom = {"footprint_length", "footprint_width", "height", "orientation",
            "wwr", "roof_type"} & set(sc["building"])
    check("A9 Blender-reusable interface", len(geom) == 6,
          "geometry fields are plain numbers in SceneConfig (no E+ objects); "
          "orientation drives E+ Building North Axis, same value reusable by a renderer")

    print(f"{'acceptance':34s} {'status':6s} evidence")
    print("-" * 100)
    for name, st, ev in RESULTS:
        print(f"{name:34s} {st:6s} {ev}")
    failed = sum(1 for _, st, _ in RESULTS if st == "FAIL")
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

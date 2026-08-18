"""Batch runner: simulate every YAML in configs/ and summarise.

CLI:
    python -m src.batch_runner --config_dir configs/

Produces outputs/batch_summary.csv with one row per scene.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .run_energyplus import run_scene
from .scene_config import SceneConfig
from .extract_outputs import extract_scene


def run_batch(config_dir: Path, project_root: Path) -> Path:
    configs = sorted(config_dir.glob("scene_*.yaml"))
    if not configs:
        raise FileNotFoundError(f"no scene_*.yaml under {config_dir}")

    rows = []
    for cfg_path in configs:
        cfg = SceneConfig.load(cfg_path)
        try:
            meta = run_scene(cfg, project_root)
            if meta["simulation_success"]:
                extract_scene(project_root / "outputs" / cfg.scene_id)
                traj = project_root / "outputs" / cfg.scene_id / "trajectory.csv"
                meta["trajectory_rows"] = sum(1 for _ in open(traj)) - 1
                meta["output_path"] = str(project_root / "outputs" / cfg.scene_id)
        except Exception as exc:  # noqa: BLE001 - record and continue batch
            meta = {"scene_id": cfg.scene_id, "simulation_success": False,
                    "fatal_errors": 1, "error": str(exc)}
        rows.append({
            "scene_id": meta.get("scene_id"),
            "simulation_success": meta.get("simulation_success"),
            "runtime_seconds": meta.get("runtime_seconds"),
            "warning_count": meta.get("warnings"),
            "severe_error_count": meta.get("severe_errors"),
            "fatal_error_count": meta.get("fatal_errors"),
            "trajectory_rows": meta.get("trajectory_rows", 0),
            "output_path": meta.get("output_path", ""),
        })

    summary = pd.DataFrame(rows)
    out = project_root / "outputs" / "batch_summary.csv"
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_dir", default="configs")
    ap.add_argument("--project-root", default=None)
    args = ap.parse_args()
    root = Path(args.project_root) if args.project_root else Path.cwd()
    run_batch(Path(args.config_dir), root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

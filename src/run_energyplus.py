"""Run EnergyPlus for one SceneConfig and grade the .err file.

CLI:
    python -m src.run_energyplus --config configs/scene_000001.yaml

Exit code 0 + "SUCCESS" on stdout only when the simulation completed and
eplusout.err contains zero Fatal Errors.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from .scene_config import SceneConfig
from .idf_builder import write_idf

ENERGYPLUS_DIR = Path(r"D:\EnergyPlusV26-1-0")
ENERGYPLUS_EXE = ENERGYPLUS_DIR / "energyplus.exe"

_FATAL = re.compile(r"^\s*\d+\s+Fatal", re.IGNORECASE)
_SEVERE = re.compile(r"^\s*\d+\s+Severe", re.IGNORECASE)
_WARN = re.compile(r"^\s*(\d+)\s+Warning", re.IGNORECASE)
_COMPLETED = re.compile(r"EnergyPlus Completed Successfully", re.IGNORECASE)


def resolve_energyplus_executable(energyplus_path: Path) -> Path:
    path = Path(energyplus_path)
    if path.is_file():
        return path
    for name in ("energyplus", "energyplus.exe"):
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"EnergyPlus executable not found under {path}; expected energyplus or energyplus.exe"
    )


def parse_err(err_path: Path) -> dict:
    counts = {"warnings": 0, "severe_errors": 0, "fatal_errors": 0,
              "completed_successfully": False}
    if not err_path.exists():
        counts["fatal_errors"] = 1  # missing .err is itself fatal
        return counts
    for line in err_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if _COMPLETED.search(line):
            counts["completed_successfully"] = True
        m = _WARN.match(line)
        if m:
            counts["warnings"] = int(m.group(1))
        if _SEVERE.match(line):
            counts["severe_errors"] = int(line.strip().split()[0])
        if _FATAL.match(line):
            counts["fatal_errors"] = int(line.strip().split()[0])
    return counts


def run_scene(cfg: SceneConfig, project_root: Path,
              energyplus_dir: Path = ENERGYPLUS_DIR,
              output_parent: str = "outputs") -> dict:
    """Simulate one scene end-to-end. Returns metadata dict."""
    if Path(output_parent).is_absolute() or ".." in Path(output_parent).parts:
        raise ValueError("output_parent must be a relative directory under project_root")
    out_dir = project_root / output_parent / cfg.scene_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg.save(out_dir / "config.yaml")
    idf_path = write_idf(cfg, out_dir / "model.idf")

    epw = cfg.weather.weather_file
    epw_path = Path(epw)
    if not epw_path.is_absolute():
        epw_path = project_root / epw
    if not epw_path.exists():
        raise FileNotFoundError(f"weather file not found: {epw_path}")

    t0 = time.time()
    energyplus_executable = resolve_energyplus_executable(energyplus_dir)
    proc = subprocess.run(
        [str(energyplus_executable),
         "-w", str(epw_path),
         "-d", str(out_dir),
         "-r",
         str(idf_path)],
        capture_output=True, text=True, timeout=600,
    )
    runtime = round(time.time() - t0, 2)

    err = parse_err(out_dir / "eplusout.err")
    success = (proc.returncode == 0 and err["fatal_errors"] == 0
               and err["completed_successfully"])

    meta = {
        "scene_id": cfg.scene_id,
        "simulation_success": success,
        "exit_code": proc.returncode,
        "runtime_seconds": runtime,
        "warnings": err["warnings"],
        "severe_errors": err["severe_errors"],
        "fatal_errors": err["fatal_errors"],
        "weather_file": str(epw_path),
        "energyplus_version": "26.1.0",
        "output_dir": str(out_dir),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--energyplus-dir", default=str(ENERGYPLUS_DIR))
    ap.add_argument("--output-parent", default="outputs")
    args = ap.parse_args()

    cfg = SceneConfig.load(args.config)
    root = Path(args.project_root) if args.project_root else Path.cwd()
    meta = run_scene(
        cfg,
        root,
        energyplus_dir=Path(args.energyplus_dir),
        output_parent=args.output_parent,
    )
    print("SUCCESS" if meta["simulation_success"] else "FAILED")
    print(json.dumps(meta, indent=2))
    return 0 if meta["simulation_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

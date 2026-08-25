from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence


def _load_plan(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"scene plan does not exist: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _run_logged(
    command: list[str], log_path: Path, timeout: int, *, cwd: Path | None = None
) -> tuple[bool, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=cwd,
        )
        log_path.write_text(
            completed.stdout + "\n" + completed.stderr, encoding="utf-8", errors="replace"
        )
        return completed.returncode == 0, f"exit_code={completed.returncode}"
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(
            (exc.stdout or "") + "\n" + (exc.stderr or "") + "\nTIMEOUT\n",
            encoding="utf-8",
            errors="replace",
        )
        return False, "timeout"


def _simulate(
    record: dict[str, Any],
    *,
    data_root: Path,
    python_bin: str,
    energyplus_dir: Path,
    timeout: int,
    force: bool,
    repository_root: Path,
) -> dict[str, Any]:
    trajectory = data_root / record["trajectory_path"]
    if trajectory.is_file() and not force:
        return {"scene_id": record["scene_id"], "stage": "simulation", "status": "skipped"}
    config = data_root / record["config_path"]
    scene_dir = trajectory.parent
    simulation_command = [
        python_bin,
        "-m",
        "src.run_energyplus",
        "--config",
        str(config),
        "--project-root",
        str(data_root),
        "--output-parent",
        "scenes",
        "--energyplus-dir",
        str(energyplus_dir),
    ]
    success, detail = _run_logged(
        simulation_command,
        data_root / "logs" / "generation" / f"{record['scene_id']}.energyplus.log",
        timeout,
        cwd=repository_root,
    )
    if success:
        success, detail = _run_logged(
            [python_bin, "-m", "src.extract_outputs", "--scene-dir", str(scene_dir)],
            data_root / "logs" / "generation" / f"{record['scene_id']}.extract.log",
            timeout,
            cwd=repository_root,
        )
    return {
        "scene_id": record["scene_id"],
        "stage": "simulation",
        "status": "ok" if success else "failed",
        "detail": detail,
    }


def _render(
    record: dict[str, Any],
    *,
    data_root: Path,
    blender_bin: str,
    renderer_script: Path,
    timeout: int,
    force: bool,
) -> dict[str, Any]:
    image_paths = [data_root / path for path in record["image_paths"]]
    if all(path.is_file() for path in image_paths) and not force:
        return {"scene_id": record["scene_id"], "stage": "render", "status": "skipped"}
    command = [
        blender_bin,
        "--background",
        "--python",
        str(renderer_script),
        "--",
        "--config",
        str(data_root / record.get("render_config_path", record["config_path"])),
        "--output-dir",
        str(image_paths[0].parent),
    ]
    success, detail = _run_logged(
        command,
        data_root / "logs" / "generation" / f"{record['scene_id']}.blender.log",
        timeout,
    )
    return {
        "scene_id": record["scene_id"],
        "stage": "render",
        "status": "ok" if success else "failed",
        "detail": detail,
    }


def _parallel(stage_name: str, records: list[dict[str, Any]], workers: int, function) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=stage_name) as executor:
        futures = {executor.submit(function, record): record for record in records}
        for completed_count, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(
                f"{stage_name} {completed_count}/{len(records)} "
                f"{result['scene_id']} {result['status']}",
                flush=True,
            )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run EnergyPlus and Blender for the FIWM scene plan")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--phase", choices=("all", "simulation", "render"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--energyplus-dir", type=Path)
    parser.add_argument("--blender-bin", default="blender")
    parser.add_argument("--simulation-timeout", type=int, default=900)
    parser.add_argument("--render-timeout", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    if args.phase in {"all", "simulation"} and args.energyplus_dir is None:
        raise SystemExit("--energyplus-dir is required for simulation")
    data_root = args.data_root.resolve()
    plan_path = args.plan or data_root / "scene_plan.jsonl"
    records = _load_plan(plan_path)
    repository_root = Path(__file__).resolve().parents[1]
    all_results: list[dict[str, Any]] = []
    if args.phase in {"all", "simulation"}:
        all_results.extend(
            _parallel(
                "simulation",
                records,
                args.workers,
                lambda record: _simulate(
                    record,
                    data_root=data_root,
                    python_bin=args.python_bin,
                    energyplus_dir=args.energyplus_dir,
                    timeout=args.simulation_timeout,
                    force=args.force,
                    repository_root=repository_root,
                ),
            )
        )
    simulation_failures = {
        result["scene_id"] for result in all_results if result["stage"] == "simulation" and result["status"] == "failed"
    }
    if args.phase in {"all", "render"}:
        render_records = [record for record in records if record["scene_id"] not in simulation_failures]
        all_results.extend(
            _parallel(
                "render",
                render_records,
                args.workers,
                lambda record: _render(
                    record,
                    data_root=data_root,
                    blender_bin=args.blender_bin,
                    renderer_script=repository_root / "scripts" / "render_blender_scene.py",
                    timeout=args.render_timeout,
                    force=args.force,
                ),
            )
        )
    status_path = data_root / "generation_status.jsonl"
    status_path.write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in all_results),
        encoding="utf-8",
    )
    failures = [result for result in all_results if result["status"] == "failed"]
    print(json.dumps({"tasks": len(all_results), "failures": len(failures)}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

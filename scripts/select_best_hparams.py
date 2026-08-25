from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, TypeVar


Value = TypeVar("Value", int, float)


@dataclass(frozen=True)
class SelectedHyperparameters:
    latent_dim: int
    pair_loss_weight: float
    interaction_dim: int
    selection_metric: str = "validation.mae"


def _score(output_root: Path, experiment: str) -> float:
    path = output_root / "sweep" / experiment / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"sweep metrics do not exist: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    score = float(metrics["validation"]["mae"])
    if not math.isfinite(score):
        raise ValueError(f"sweep validation MAE is not finite: {experiment}")
    return score


def _select(output_root: Path, candidates: dict[str, Value]) -> Value:
    scored = [(_score(output_root, experiment), value) for experiment, value in candidates.items()]
    return min(scored, key=lambda item: (item[0], item[1]))[1]


def select_best_hyperparameters(output_root: str | Path) -> SelectedHyperparameters:
    root = Path(output_root)
    return SelectedHyperparameters(
        latent_dim=int(
            _select(
                root,
                {"sweep_latent32": 32, "sweep_latent64": 64, "sweep_latent128": 128},
            )
        ),
        pair_loss_weight=float(
            _select(
                root,
                {"sweep_pair025": 0.25, "sweep_pair050": 0.5, "sweep_pair100": 1.0},
            )
        ),
        interaction_dim=int(
            _select(
                root,
                {
                    "sweep_interaction16": 16,
                    "sweep_interaction32": 32,
                    "sweep_interaction64": 64,
                },
            )
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select FIWM hyperparameters from completed sweeps")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shell", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected = select_best_hyperparameters(args.output_root)
    payload = asdict(selected)
    (args.output_root / "selected_hparams.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.shell:
        print(
            f"{selected.latent_dim}|{selected.pair_loss_weight}|{selected.interaction_dim}"
        )
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

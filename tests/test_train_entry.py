from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from pgwm.evaluation.evaluator import evaluate_model
from pgwm.evaluation.metrics import compute_forecast_metrics
from pgwm.training.checkpoint import load_checkpoint, save_checkpoint
from pgwm.training.engine import train_one_epoch
from pgwm.training.losses import LossConfig
from scripts.select_best_hparams import select_best_hyperparameters
from train import build_parser, resolve_runtime


class _ToyForecaster(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        prediction = torch.zeros_like(batch["target_energy"]) + self.bias
        return {"prediction": prediction, "base_prediction": prediction}


class TrainEntryTests(unittest.TestCase):
    def test_metrics_cover_trajectory_and_intervention_effect(self) -> None:
        target = torch.tensor([[[1.0], [3.0]]])
        prediction = torch.tensor([[[2.0], [1.0]]])
        base_target = torch.tensor([[[0.0], [1.0]]])
        base_prediction = torch.tensor([[[0.5], [-0.5]]])

        metrics = compute_forecast_metrics(
            prediction,
            target,
            base_prediction=base_prediction,
            base_target=base_target,
            pair_valid=torch.tensor([True]),
        )

        self.assertAlmostEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], (2.5) ** 0.5)
        self.assertAlmostEqual(metrics["intervention_effect_mae"], 0.5)
        self.assertAlmostEqual(metrics["intervention_direction_accuracy"], 1.0)

    def test_checkpoint_restores_optimizer_and_progress(self) -> None:
        torch.manual_seed(3)
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        original = {key: value.detach().clone() for key, value in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "last.pt"
            save_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                epoch=7,
                global_step=91,
                best_metric=0.25,
                config={"model": "fiwm"},
            )
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(10.0)
            state = load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                map_location="cpu",
                restore_rng=False,
            )

        self.assertEqual(state.epoch, 7)
        self.assertEqual(state.global_step, 91)
        self.assertEqual(state.best_metric, 0.25)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]))

    def test_cli_accepts_every_argument_emitted_by_eight_gpu_runner(self) -> None:
        args = build_parser().parse_args(
            [
                "--experiment", "smoke_fiwm",
                "--model", "fiwm",
                "--variant", "default",
                "--seed", "0",
                "--data-root", "data/pgwm",
                "--output-dir", "runs/smoke_fiwm",
                "--precision", "bf16",
                "--latent-dim", "64",
                "--pair-loss-weight", "1.0",
                "--interaction-dim", "32",
                "--max-epochs", "1",
                "--data-fraction", "0.02",
                "--batch-size-scale", "1.0",
                "--gradient-accumulation-scale", "1",
                "--eval-splits", "id,cross_building,cross_weather,single_ood,two_factor,three_factor",
                "--save-best",
            ]
        )

        self.assertEqual(args.model, "fiwm")
        self.assertEqual(args.precision, "bf16")
        self.assertEqual(args.eval_splits[-1], "three_factor")
        self.assertTrue(args.save_best)

    def test_formal_runtime_never_silently_falls_back_to_cpu(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            resolve_runtime("cpu", precision="bf16", allow_small_data=False)
        device, dtype = resolve_runtime(
            "cpu", precision="fp32", allow_small_data=True
        )
        self.assertEqual(device.type, "cpu")
        self.assertEqual(dtype, torch.float32)

    def test_formal_single_task_requires_exactly_one_visible_gpu(self) -> None:
        with (
            mock.patch("train.torch.cuda.is_available", return_value=True),
            mock.patch("train.torch.cuda.is_bf16_supported", return_value=True),
            mock.patch("train.torch.cuda.device_count", return_value=2),
        ):
            with self.assertRaisesRegex(RuntimeError, "exactly 1 visible GPU"):
                resolve_runtime("cuda", precision="bf16", allow_small_data=False)

    def test_training_engine_performs_an_optimizer_update(self) -> None:
        model = _ToyForecaster()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = {
            "target_energy": torch.ones(2, 2, 1),
            "base_target_energy": torch.zeros(2, 2, 1),
            "pair_valid": torch.zeros(2, dtype=torch.bool),
        }

        result = train_one_epoch(
            model,
            [batch],
            optimizer=optimizer,
            scheduler=None,
            loss_config=LossConfig(
                dynamics_weight=0.0,
                environment_weight=0.0,
                energy_weight=0.0,
                pair_weight=0.0,
                stability_weight=0.0,
                temporal_weight=0.0,
                regularization_weight=0.0,
            ),
            device=torch.device("cpu"),
            precision="fp32",
            gradient_accumulation_steps=1,
            max_grad_norm=1.0,
            global_step=0,
        )

        self.assertEqual(result.global_step, 1)
        self.assertGreater(model.bias.item(), 0.0)

    def test_partial_accumulation_window_keeps_gradient_scale(self) -> None:
        batch = {
            "target_energy": torch.ones(2, 2, 1),
            "base_target_energy": torch.zeros(2, 2, 1),
            "pair_valid": torch.zeros(2, dtype=torch.bool),
        }
        loss_config = LossConfig(
            dynamics_weight=0.0,
            environment_weight=0.0,
            energy_weight=0.0,
            pair_weight=0.0,
            stability_weight=0.0,
            temporal_weight=0.0,
            regularization_weight=0.0,
        )

        def update(accumulation_steps: int) -> float:
            model = _ToyForecaster()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            train_one_epoch(
                model,
                [batch],
                optimizer=optimizer,
                scheduler=None,
                loss_config=loss_config,
                device=torch.device("cpu"),
                precision="fp32",
                gradient_accumulation_steps=accumulation_steps,
                max_grad_norm=1.0,
                global_step=0,
            )
            return model.bias.item()

        self.assertAlmostEqual(update(1), update(4), places=6)

    def test_sweep_selection_feeds_main_and_ablation_parameters(self) -> None:
        scores = {
            "sweep_latent32": 2.0,
            "sweep_latent64": 1.0,
            "sweep_latent128": 3.0,
            "sweep_pair025": 1.5,
            "sweep_pair050": 0.8,
            "sweep_pair100": 1.2,
            "sweep_interaction16": 1.1,
            "sweep_interaction32": 0.9,
            "sweep_interaction64": 1.4,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for experiment, score in scores.items():
                output = root / "sweep" / experiment
                output.mkdir(parents=True)
                (output / "metrics.json").write_text(
                    '{"validation":{"mae":' + str(score) + "}}",
                    encoding="utf-8",
                )

            selected = select_best_hyperparameters(root)

        self.assertEqual(selected.latent_dim, 64)
        self.assertEqual(selected.pair_loss_weight, 0.5)
        self.assertEqual(selected.interaction_dim, 32)

    def test_prediction_export_keeps_one_window_per_scene(self) -> None:
        model = _ToyForecaster()
        batch = {
            "target_energy": torch.ones(2, 2, 4),
            "target_energy_raw": torch.ones(2, 2, 4),
            "base_target_energy_raw": torch.zeros(2, 2, 4),
            "energy_mean": torch.zeros(2, 4),
            "energy_std": torch.ones(2, 4),
            "pair_valid": torch.zeros(2, dtype=torch.bool),
            "scene_id": ["scene_000001", "scene_000001"],
            "evaluation_setting": ["id", "id"],
            "intervention_type": ["base", "base"],
            "window_start": [0, 24],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluate_model(
                model,
                [batch],
                device=torch.device("cpu"),
                precision="fp32",
                output_dir=temp_dir,
                split_name="test",
            )
            rows = (Path(temp_dir) / "test_predictions.csv").read_text(
                encoding="utf-8"
            ).splitlines()

        self.assertEqual(len(rows), 1 + 2 * 4)

    def test_training_engine_stops_on_non_finite_loss(self) -> None:
        model = _ToyForecaster()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = {
            "target_energy": torch.full((1, 1, 1), float("nan")),
            "base_target_energy": torch.zeros(1, 1, 1),
            "pair_valid": torch.zeros(1, dtype=torch.bool),
        }

        with self.assertRaisesRegex(RuntimeError, "non-finite training loss"):
            train_one_epoch(
                model,
                [batch],
                optimizer=optimizer,
                scheduler=None,
                loss_config=LossConfig(),
                device=torch.device("cpu"),
                precision="fp32",
                gradient_accumulation_steps=1,
                max_grad_norm=1.0,
                global_step=0,
            )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
import warnings

import torch

from pgwm.models.common import ModelConfig
from pgwm.models.factory import build_model
from pgwm.training.losses import LossConfig, compute_losses


def make_batch(batch_size: int = 2, history: int = 8, forecast: int = 4) -> dict:
    torch.manual_seed(7)
    batch = {
        "history_energy": torch.randn(batch_size, history, 4),
        "history_weather": torch.randn(batch_size, history, 4),
        "history_control": torch.randn(batch_size, history, 2),
        "future_weather": torch.randn(batch_size, forecast, 4),
        "future_control": torch.randn(batch_size, forecast, 2),
        "target_energy": torch.randn(batch_size, forecast, 4),
        "base_history_energy": torch.randn(batch_size, history, 4),
        "base_future_weather": torch.randn(batch_size, forecast, 4),
        "base_future_control": torch.randn(batch_size, forecast, 2),
        "base_target_energy": torch.randn(batch_size, forecast, 4),
        "context": torch.randn(batch_size, 8),
        "base_context": torch.randn(batch_size, 8),
        "visual_features": torch.randn(batch_size, 384),
        "visual_features_valid": torch.ones(batch_size, dtype=torch.bool),
        "base_visual_features": torch.randn(batch_size, 384),
        "base_visual_features_valid": torch.ones(batch_size, dtype=torch.bool),
        "images": torch.zeros(batch_size, 3, 3, 32, 32),
        "base_images": torch.zeros(batch_size, 3, 3, 32, 32),
        "intervention_mask": torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        "pair_valid": torch.ones(batch_size, dtype=torch.bool),
    }
    return batch


class ModelContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ModelConfig(
            history_length=8,
            forecast_length=4,
            latent_dim=16,
            interaction_dim=8,
            d_model=32,
            num_layers=1,
            num_heads=4,
            vision_backbone="precomputed",
        )

    def test_all_scheduled_models_predict_real_energy_trajectories(self) -> None:
        batch = make_batch()
        for name in ("patchtst", "timesnet", "conditional_transformer", "blackbox_wm", "fiwm"):
            with self.subTest(model=name):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    model = build_model(name, self.config, variant="default")
                    output = model(batch)
                self.assertEqual(tuple(output["prediction"].shape), (2, 4, 4))
                self.assertEqual(tuple(output["base_prediction"].shape), (2, 4, 4))
                self.assertTrue(torch.isfinite(output["prediction"]).all())
                self.assertGreater(sum(parameter.numel() for parameter in model.parameters()), 0)

    def test_fiwm_routes_only_labeled_intervention_mechanisms(self) -> None:
        batch = make_batch()
        model = build_model("fiwm", self.config, variant="default")

        output = model(batch)

        self.assertEqual(tuple(output["mechanism_updates"].shape), (2, 4, 3, 16))
        self.assertTrue(torch.equal(output["active_mechanisms"], batch["intervention_mask"]))
        inactive = 1.0 - batch["intervention_mask"][:, None, :, None]
        routed_inactive = output["routed_mechanism_updates"] * inactive
        self.assertEqual(torch.count_nonzero(routed_inactive).item(), 0)
        self.assertEqual(tuple(output["environment_reconstruction"].shape), (2, 4))
        self.assertEqual(tuple(output["energy_reconstruction"].shape), (2, 4))

    def test_pair_loss_uses_predicted_intervention_effect(self) -> None:
        batch = make_batch(batch_size=1)
        batch["target_energy"] = torch.full((1, 4, 4), 3.0)
        batch["base_target_energy"] = torch.full((1, 4, 4), 1.0)
        output = {
            "prediction": torch.full((1, 4, 4), 2.0, requires_grad=True),
            "base_prediction": torch.full((1, 4, 4), 1.0, requires_grad=True),
        }

        losses = compute_losses(output, batch, LossConfig(pair_weight=2.0))

        self.assertAlmostEqual(losses["pair"].item(), 1.0)
        self.assertAlmostEqual(losses["forecast"].item(), 1.0)
        self.assertAlmostEqual(losses["total"].item(), 3.0)

    def test_explicit_geometry_is_only_visible_to_explicit_context_variant(self) -> None:
        config = ModelConfig(
            history_length=8,
            forecast_length=4,
            latent_dim=16,
            interaction_dim=8,
            d_model=32,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
            vision_backbone="precomputed",
        )
        batch = make_batch()
        changed = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        changed["context"] = batch["context"] + 100.0
        changed["base_context"] = batch["base_context"] + 100.0

        default_model = build_model("fiwm", config, variant="default").eval()
        explicit_model = build_model("fiwm", config, variant="explicit_context").eval()
        with torch.no_grad():
            default_before = default_model(batch)["prediction"]
            default_after = default_model(changed)["prediction"]
            explicit_before = explicit_model(batch)["prediction"]
            explicit_after = explicit_model(changed)["prediction"]

        self.assertTrue(torch.equal(default_before, default_after))
        self.assertFalse(torch.equal(explicit_before, explicit_after))

    def test_base_dynamics_uses_absolute_future_weather_without_intervention_flag(self) -> None:
        config = ModelConfig(
            history_length=8,
            forecast_length=4,
            latent_dim=16,
            interaction_dim=8,
            d_model=32,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
            vision_backbone="precomputed",
        )
        batch = make_batch()
        batch["intervention_mask"] = torch.zeros_like(batch["intervention_mask"])
        changed = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        changed["future_weather"] = batch["future_weather"] + 4.0
        model = build_model("fiwm", config, variant="default").eval()

        with torch.no_grad():
            before = model(batch)["prediction"]
            after = model(changed)["prediction"]

        self.assertFalse(torch.equal(before, after))

    def test_target_latent_encoder_receives_reconstruction_gradient(self) -> None:
        batch = make_batch()
        model = build_model("fiwm", self.config, variant="default")

        output = model(batch)
        losses = compute_losses(output, batch, LossConfig())
        losses["total"].backward()

        gradient_total = sum(
            float(parameter.grad.abs().sum())
            for parameter in model.target_encoder.parameters()
            if parameter.grad is not None
        )
        self.assertGreater(gradient_total, 0.0)


if __name__ == "__main__":
    unittest.main()

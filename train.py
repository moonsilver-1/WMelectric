from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, RandomSampler, Subset

from pgwm.data.dataset import InterventionalEnergyDataset, collate_interventional_batch
from pgwm.data.schema import ALLOWED_EVALUATION_SETTINGS, load_manifest
from pgwm.data.validation import validate_dataset
from pgwm.evaluation.evaluator import evaluate_model
from pgwm.models.common import ModelConfig
from pgwm.models.factory import MODEL_NAMES, build_model
from pgwm.training.checkpoint import load_checkpoint, save_checkpoint
from pgwm.training.engine import train_one_epoch
from pgwm.training.losses import LossConfig


def _comma_separated_settings(value: str) -> tuple[str, ...]:
    settings = tuple(item.strip() for item in value.split(",") if item.strip())
    invalid = sorted(set(settings).difference(ALLOWED_EVALUATION_SETTINGS))
    if not settings or invalid:
        raise argparse.ArgumentTypeError(
            f"invalid evaluation settings: {', '.join(invalid) if invalid else value}"
        )
    return settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Factorized Interventional World Model"
    )
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), required=True)
    parser.add_argument("--variant", default="default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--allow-small-data", action="store_true")
    parser.add_argument("--validate-only", action="store_true")

    parser.add_argument("--history-length", type=int, default=168)
    parser.add_argument("--forecast-length", type=int, default=24)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--interaction-dim", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--vision-backbone", choices=("precomputed", "dinov2", "tiny"), default="precomputed"
    )
    parser.add_argument("--vision-model-name", default="facebook/dinov2-small")

    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batch-size-scale", type=float, default=1.0)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--gradient-accumulation-scale", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--samples-per-epoch", type=int, default=131072)
    parser.add_argument("--validation-samples", type=int, default=32768)
    parser.add_argument(
        "--eval-splits",
        type=_comma_separated_settings,
        default=tuple(sorted(ALLOWED_EVALUATION_SETTINGS)),
    )
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--no-auto-resume", action="store_true")
    parser.add_argument("--resume", type=Path)

    parser.add_argument("--forecast-loss-weight", type=float, default=1.0)
    parser.add_argument("--dynamics-loss-weight", type=float, default=0.1)
    parser.add_argument("--environment-loss-weight", type=float, default=0.1)
    parser.add_argument("--energy-loss-weight", type=float, default=0.1)
    parser.add_argument("--pair-loss-weight", type=float, default=1.0)
    parser.add_argument("--stability-loss-weight", type=float, default=0.05)
    parser.add_argument("--temporal-loss-weight", type=float, default=0.05)
    parser.add_argument("--regularization-loss-weight", type=float, default=1e-4)
    return parser


def resolve_runtime(
    requested_device: str,
    *,
    precision: str,
    allow_small_data: bool,
) -> tuple[torch.device, torch.dtype]:
    if requested_device == "cpu":
        if not allow_small_data:
            raise RuntimeError("formal training requires CUDA and cannot use CPU")
        if precision != "fp32":
            raise RuntimeError("CPU interface tests require --precision fp32")
        return torch.device("cpu"), torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Formal training cannot fall back to CPU. "
            "Use --device cpu --precision fp32 --allow-small-data only for interface tests."
        )
    if requested_device not in {"auto", "cuda"}:
        raise RuntimeError(f"unsupported device: {requested_device}")
    visible_gpu_count = torch.cuda.device_count()
    if not allow_small_data and visible_gpu_count != 1:
        raise RuntimeError(
            f"formal single-task training requires exactly 1 visible GPU, got {visible_gpu_count}; "
            "set CUDA_VISIBLE_DEVICES to one GPU"
        )
    if not allow_small_data and precision != "bf16":
        raise RuntimeError("formal training requires --precision bf16")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("the visible CUDA device does not support BF16")
    return torch.device("cuda:0"), torch.bfloat16 if precision == "bf16" else torch.float32


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _loader(
    dataset: InterventionalEnergyDataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    sampler=None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        collate_fn=collate_interventional_batch,
        drop_last=False,
    )


def _scheduler(optimizer: AdamW, *, total_steps: int, warmup_fraction: float) -> LambdaLR:
    warmup_steps = max(1, round(total_steps * warmup_fraction))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, multiplier)


def _validate_numeric_arguments(args: argparse.Namespace) -> None:
    positive = {
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "batch_size_scale": args.batch_size_scale,
        "gradient_accumulation": args.gradient_accumulation,
        "gradient_accumulation_scale": args.gradient_accumulation_scale,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "eval_every": args.eval_every,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise ValueError(f"arguments must be positive: {', '.join(invalid)}")
    if not 0.0 < args.data_fraction <= 1.0:
        raise ValueError("data_fraction must be in (0, 1]")
    if not 0.0 <= args.warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if (
        args.num_workers < 0
        or args.limit_batches < 0
        or args.samples_per_epoch < 0
        or args.validation_samples < 0
    ):
        raise ValueError(
            "num_workers, limit_batches, samples_per_epoch, and validation_samples must be non-negative"
        )


def run(args: argparse.Namespace) -> dict[str, object]:
    _validate_numeric_arguments(args)
    device, _ = resolve_runtime(
        args.device, precision=args.precision, allow_small_data=args.allow_small_data
    )
    dataset_summary = validate_dataset(args.data_root, formal=not args.allow_small_data)
    if args.vision_backbone == "precomputed":
        missing_embeddings = [
            record.scene_id
            for record in load_manifest(args.data_root / "manifest.jsonl")
            if not record.visual_embedding_path
        ]
        if missing_embeddings:
            raise RuntimeError(
                "precomputed vision mode requires DINOv2 features for every scene; missing: "
                + ", ".join(missing_embeddings[:10])
            )
    missing_arrays = [
        record.scene_id
        for record in load_manifest(args.data_root / "manifest.jsonl")
        if not record.trajectory_array_path
    ]
    if missing_arrays and not args.allow_small_data:
        raise RuntimeError(
            "formal training requires binary trajectory arrays; missing: "
            + ", ".join(missing_arrays[:10])
        )
    if args.validate_only:
        return {"runtime": str(device), "dataset": dataset_summary.to_dict()}

    _set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configuration = vars(args).copy()
    configuration["data_root"] = str(args.data_root.resolve())
    configuration["output_dir"] = str(args.output_dir.resolve())
    configuration["resume"] = str(args.resume) if args.resume else None
    configuration["eval_splits"] = list(args.eval_splits)
    (args.output_dir / "config.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    batch_size = max(1, math.floor(args.batch_size * args.batch_size_scale))
    accumulation_steps = args.gradient_accumulation * args.gradient_accumulation_scale
    train_dataset = InterventionalEnergyDataset(
        args.data_root,
        split="train",
        history_length=args.history_length,
        forecast_length=args.forecast_length,
        stride=args.stride,
        data_fraction=args.data_fraction,
        variant=args.variant,
    )
    validation_dataset = InterventionalEnergyDataset(
        args.data_root,
        split="validation",
        evaluation_settings=args.eval_splits,
        history_length=args.history_length,
        forecast_length=args.forecast_length,
        stride=args.stride,
        data_fraction=args.data_fraction,
        variant=args.variant,
    )
    test_dataset = InterventionalEnergyDataset(
        args.data_root,
        split="test",
        evaluation_settings=args.eval_splits,
        history_length=args.history_length,
        forecast_length=args.forecast_length,
        stride=args.stride,
        data_fraction=args.data_fraction,
        variant=args.variant,
    )
    train_sampler = None
    if args.samples_per_epoch > 0 and args.samples_per_epoch < len(train_dataset):
        train_sampler = RandomSampler(
            train_dataset,
            replacement=True,
            num_samples=args.samples_per_epoch,
        )
    train_loader = _loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        device=device,
        sampler=train_sampler,
    )
    epoch_validation_dataset = validation_dataset
    if args.validation_samples > 0 and args.validation_samples < len(validation_dataset):
        validation_indices = torch.linspace(
            0,
            len(validation_dataset) - 1,
            steps=args.validation_samples,
            dtype=torch.int64,
        ).unique().tolist()
        epoch_validation_dataset = Subset(validation_dataset, validation_indices)
    epoch_validation_loader = _loader(
        epoch_validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )
    test_loader = _loader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
    )

    model_config = ModelConfig(
        history_length=args.history_length,
        forecast_length=args.forecast_length,
        latent_dim=args.latent_dim,
        interaction_dim=args.interaction_dim,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        vision_backbone=args.vision_backbone,
        vision_model_name=args.vision_model_name,
    )
    model = build_model(args.model, model_config, variant=args.variant).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    run_metadata = {
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "visible_gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation_steps,
        "correction_mode": os.environ.get("PGWM_CORRECTION_MODE", "none"),
        "dataset": dataset_summary.to_dict(),
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    batches_per_epoch = args.limit_batches or len(train_loader)
    optimizer_steps_per_epoch = math.ceil(batches_per_epoch / accumulation_steps)
    scheduler = _scheduler(
        optimizer,
        total_steps=max(1, args.max_epochs * optimizer_steps_per_epoch),
        warmup_fraction=args.warmup_fraction,
    )
    loss_config = LossConfig(
        forecast_weight=args.forecast_loss_weight,
        dynamics_weight=args.dynamics_loss_weight,
        environment_weight=args.environment_loss_weight,
        energy_weight=args.energy_loss_weight,
        pair_weight=0.0 if args.variant == "no_pair_loss" else args.pair_loss_weight,
        stability_weight=args.stability_loss_weight,
        temporal_weight=args.temporal_loss_weight,
        regularization_weight=args.regularization_loss_weight,
    )

    start_epoch = 0
    global_step = 0
    best_metric = float("inf")
    resume_path = args.resume
    automatic_checkpoint = args.output_dir / "last.pt"
    if resume_path is None and not args.no_auto_resume and automatic_checkpoint.is_file():
        resume_path = automatic_checkpoint
    if resume_path is not None:
        state = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )
        start_epoch = state.epoch + 1
        global_step = state.global_step
        best_metric = state.best_metric

    history_path = args.output_dir / "history.jsonl"
    epochs_without_improvement = 0
    for epoch in range(start_epoch, args.max_epochs):
        epoch_result = train_one_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_config=loss_config,
            device=device,
            precision=args.precision,
            gradient_accumulation_steps=accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            global_step=global_step,
            limit_batches=args.limit_batches,
        )
        global_step = epoch_result.global_step
        record: dict[str, object] = {
            "epoch": epoch,
            "global_step": global_step,
            "optimizer_steps": epoch_result.optimizer_steps,
            "train": epoch_result.losses,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        improved = False
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.max_epochs:
            validation_metrics = evaluate_model(
                model,
                epoch_validation_loader,
                device=device,
                precision=args.precision,
                split_name="validation",
                limit_batches=args.limit_batches,
            )
            record["validation"] = validation_metrics
            validation_mae = float(validation_metrics["mae"])
            improved = validation_mae < best_metric
            if improved:
                best_metric = validation_mae
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        save_checkpoint(
            automatic_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            global_step=global_step,
            best_metric=best_metric,
            config=configuration,
        )
        if improved and args.save_best:
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                best_metric=best_metric,
                config=configuration,
            )
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            break

    best_path = args.output_dir / "best.pt"
    if best_path.is_file():
        load_checkpoint(best_path, model=model, map_location=device, restore_rng=False)
    validation_metrics = evaluate_model(
        model,
        _loader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            device=device,
        ),
        device=device,
        precision=args.precision,
        output_dir=args.output_dir,
        split_name="validation",
        limit_batches=args.limit_batches,
    )
    test_metrics = evaluate_model(
        model,
        test_loader,
        device=device,
        precision=args.precision,
        output_dir=args.output_dir,
        split_name="test",
        limit_batches=args.limit_batches,
    )
    final_metrics = {
        "experiment": args.experiment,
        "model": args.model,
        "variant": args.variant,
        "seed": args.seed,
        "best_validation_mae": best_metric,
        "validation": validation_metrics,
        "test": test_metrics,
        "dataset": dataset_summary.to_dict(),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(final_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return final_metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.validate_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

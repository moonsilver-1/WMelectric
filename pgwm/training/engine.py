from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch import nn
from torch.optim import Optimizer

from .losses import LossConfig, compute_losses


@dataclass(frozen=True)
class EpochResult:
    losses: dict[str, float]
    global_step: int
    optimizer_steps: int


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[dict[str, Any]],
    *,
    optimizer: Optimizer,
    scheduler: Any,
    loss_config: LossConfig,
    device: torch.device,
    precision: str,
    gradient_accumulation_steps: int,
    max_grad_norm: float,
    global_step: int,
    limit_batches: int = 0,
) -> EpochResult:
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals: dict[str, float] = {}
    batch_count = 0
    optimizer_steps = 0
    for batch_index, raw_batch in enumerate(loader):
        if limit_batches and batch_index >= limit_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        with _autocast_context(device, precision):
            output = model(batch)
            losses = compute_losses(output, batch, loss_config)
            scaled_loss = losses["total"] / gradient_accumulation_steps
        if not bool(torch.isfinite(losses["total"])):
            raise RuntimeError(f"non-finite training loss at batch {batch_index}")
        scaled_loss.backward()
        batch_count += 1
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach().cpu())

        is_accumulation_boundary = batch_count % gradient_accumulation_steps == 0
        if is_accumulation_boundary:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            global_step += 1
            optimizer_steps += 1

    if batch_count == 0:
        raise RuntimeError("training loader produced no batches")
    if batch_count % gradient_accumulation_steps:
        remainder = batch_count % gradient_accumulation_steps
        correction = gradient_accumulation_steps / remainder
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(correction)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        global_step += 1
        optimizer_steps += 1
    return EpochResult(
        losses={name: value / batch_count for name, value in totals.items()},
        global_step=global_step,
        optimizer_steps=optimizer_steps,
    )

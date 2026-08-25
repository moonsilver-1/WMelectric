from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _device(name: str, allow_cpu: bool) -> torch.device:
    if name == "cpu":
        if not allow_cpu:
            raise RuntimeError("CPU feature extraction requires --allow-cpu")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for formal DINOv2 feature extraction")
    return torch.device("cuda:0")


def _save_feature(path: Path, feature: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    torch.save(feature.cpu(), temporary)
    os.replace(temporary, path)


def precompute(
    data_root: str | Path,
    *,
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 32,
    device_name: str = "cuda",
    allow_cpu: bool = False,
    force: bool = False,
) -> int:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    root = Path(data_root)
    manifest_path = root / "manifest.jsonl"
    records = _load_manifest(manifest_path)
    pending = [
        record
        for record in records
        if force or not (root / "features" / f"{record['scene_id']}.pt").is_file()
    ]
    processor = None
    model = None
    device = None
    if pending:
        device = _device(device_name, allow_cpu)
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = Dinov2Model.from_pretrained(model_name).to(device).eval()
        model.requires_grad_(False)
    for start in range(0, len(pending), batch_size):
        scene_batch = pending[start : start + batch_size]
        images: list[Image.Image] = []
        for record in scene_batch:
            for relative_path in record["image_paths"]:
                with Image.open(root / relative_path) as source:
                    images.append(source.convert("RGB").copy())
        assert processor is not None and model is not None and device is not None
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)
        context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.no_grad()
        )
        with torch.no_grad(), context:
            encoded = model(pixel_values=pixel_values).last_hidden_state[:, 0].float()
        encoded = encoded.reshape(len(scene_batch), 3, -1)
        if encoded.shape[-1] != 384:
            raise RuntimeError(f"DINOv2 feature width must be 384, got {encoded.shape[-1]}")
        for record, feature in zip(scene_batch, encoded):
            _save_feature(root / "features" / f"{record['scene_id']}.pt", feature)
        print(f"features {min(start + batch_size, len(pending))}/{len(pending)}", flush=True)

    for record in records:
        feature_path = Path("features") / f"{record['scene_id']}.pt"
        if not (root / feature_path).is_file():
            raise FileNotFoundError(f"visual feature is missing: {feature_path}")
        record["visual_embedding_path"] = feature_path.as_posix()
    temporary_manifest = manifest_path.with_suffix(".jsonl.tmp")
    temporary_manifest.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    os.replace(temporary_manifest, manifest_path)
    return len(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Precompute frozen DINOv2 visual features")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-name", default="facebook/dinov2-small")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    count = precompute(
        args.data_root,
        model_name=args.model_name,
        batch_size=args.batch_size,
        device_name=args.device,
        allow_cpu=args.allow_cpu,
        force=args.force,
    )
    print(json.dumps({"visual_embedding_count": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

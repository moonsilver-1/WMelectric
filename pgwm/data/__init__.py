"""Dataset contracts and PyTorch input pipelines for FIWM."""

from .schema import DatasetSummary, SceneRecord, load_manifest
from .validation import DatasetValidationError, validate_dataset

__all__ = [
    "DatasetSummary",
    "DatasetValidationError",
    "SceneRecord",
    "load_manifest",
    "validate_dataset",
]

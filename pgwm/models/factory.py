from __future__ import annotations

from torch import nn

from .baselines import (
    BlackBoxWorldModel,
    ConditionalTransformerForecaster,
    PatchTSTForecaster,
    TimesNetForecaster,
)
from .common import ModelConfig
from .fiwm import FactorizedInterventionalWorldModel


MODEL_NAMES = frozenset(
    {"patchtst", "timesnet", "conditional_transformer", "blackbox_wm", "fiwm"}
)


def build_model(name: str, config: ModelConfig, *, variant: str = "default") -> nn.Module:
    if name == "patchtst":
        return PatchTSTForecaster(config)
    if name == "timesnet":
        return TimesNetForecaster(config)
    if name == "conditional_transformer":
        return ConditionalTransformerForecaster(config)
    if name == "blackbox_wm":
        return BlackBoxWorldModel(config)
    if name == "fiwm":
        return FactorizedInterventionalWorldModel(config, variant=variant)
    raise ValueError(f"unsupported model: {name}; expected one of {sorted(MODEL_NAMES)}")

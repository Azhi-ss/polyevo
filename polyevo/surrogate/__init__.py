"""Polymer property surrogate models: MMPolymer + AGMF and OOF Stacking."""

from __future__ import annotations

__all__ = [
    "AGMF",
    "BaselineFoldModel",
    "MMPolymerModel",
    "MMPolymerPredictor",
    "PolymerFeaturizer",
    "PolymerSmilesTokenizer",
    "StackingEnsembler",
    "default_baselines",
    "load",
    "train_cv",
]


def __getattr__(name: str):
    if name == "AGMF":
        from .agmf import AGMF

        return AGMF
    if name == "MMPolymerModel":
        from .model import MMPolymerModel

        return MMPolymerModel
    if name in ("PolymerFeaturizer", "PolymerSmilesTokenizer"):
        from . import featurizer

        return getattr(featurizer, name)
    if name == "StackingEnsembler":
        from .stacking import StackingEnsembler

        return StackingEnsembler
    if name in ("BaselineFoldModel", "default_baselines"):
        from . import baselines

        return getattr(baselines, name)
    if name in ("MMPolymerPredictor", "load"):
        from . import predictor

        return getattr(predictor, name)
    if name == "train_cv":
        from .train import train_cv

        return train_cv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Out-of-fold Stacking ensembler with model selection and uncertainty estimate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import Ridge


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    diff = np.asarray(y_true, dtype=float).ravel() - np.asarray(y_pred, dtype=float).ravel()
    return float(np.sqrt(np.mean(diff**2)))


class StackingEnsembler:
    """K-fold OOF stacking meta-learner over multiple base property predictors.

    Mirrors the stacking workflow used in polymer property benchmarking:
      1. Optional worst-k model filtering while preserving primary neural models.
      2. Fit one meta-learner per CV fold on base-model OOF predictions.
      3. Average fold meta-learners at inference time to yield ``(mean, std)``.
    """

    def __init__(
        self,
        meta_estimator=None,
        filter_size: int = 1,
        always_keep: Iterable[str] = ("MMPolymer", "AGMF"),
    ):
        self.meta_estimator = meta_estimator if meta_estimator is not None else Ridge(alpha=1.0)
        self.filter_size = filter_size
        self.always_keep = tuple(always_keep)
        self.selected_keys: list[str] = []
        self.fold_models: list = []

    def select_models(
        self,
        oof_preds: dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> list[str]:
        keys = list(oof_preds.keys())
        if self.filter_size <= 0 or len(keys) <= self.filter_size:
            return keys

        scores = [_rmse(y_true, oof_preds[k]) for k in keys]
        # Descending RMSE -> drop the first `filter_size` worst models
        order = np.argsort(scores)[::-1]
        kept = [keys[i] for i in order[self.filter_size :]]
        for k in keys:
            if any(tag in k for tag in self.always_keep) and k not in kept:
                kept.append(k)
        # Preserve original insertion order for deterministic feature column ordering
        return [k for k in keys if k in kept]

    @staticmethod
    def _stack_matrix(preds: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
        cols = [np.asarray(preds[k], dtype=float).reshape(-1, 1) for k in keys]
        return np.concatenate(cols, axis=1)

    def fit(
        self,
        oof_preds: dict[str, np.ndarray],
        y_true: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
        out_dir: Optional[str | Path] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y_true, dtype=float).ravel()
        self.selected_keys = self.select_models(oof_preds, y)
        X = self._stack_matrix(oof_preds, self.selected_keys)

        oof_out = np.zeros_like(y, dtype=float)
        self.fold_models = []
        out_path = Path(out_dir) if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "selected_keys.json").write_text(
                json.dumps(self.selected_keys, indent=2), encoding="utf-8"
            )

        for fold, (tr_idx, te_idx) in enumerate(splits):
            model = clone(self.meta_estimator)
            model.fit(X[tr_idx], y[tr_idx])
            oof_out[te_idx] = np.asarray(model.predict(X[te_idx]), dtype=float).ravel()
            self.fold_models.append(model)
            if out_path is not None:
                joblib.dump(model, out_path / f"stacking_{fold}.joblib")

        oof_std = np.std(X, axis=1)
        return oof_out, oof_std

    def predict(self, base_preds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not self.fold_models:
            raise RuntimeError("StackingEnsembler must be fitted or loaded before predict().")
        X = self._stack_matrix(base_preds, self.selected_keys)
        preds = np.stack([np.asarray(m.predict(X), dtype=float).ravel() for m in self.fold_models], axis=0)
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    @classmethod
    def load(cls, out_dir: str | Path) -> "StackingEnsembler":
        out_path = Path(out_dir)
        keys = json.loads((out_path / "selected_keys.json").read_text(encoding="utf-8"))
        fold_files = sorted(out_path.glob("stacking_*.joblib"))
        if not fold_files:
            raise FileNotFoundError(f"No stacking_*.joblib files found in {out_path}")
        obj = cls()
        obj.selected_keys = list(keys)
        obj.fold_models = [joblib.load(p) for p in fold_files]
        return obj

"""Lightweight Morgan-fingerprint ML baselines for stacking alongside MMPolymer."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge


def morgan_fingerprints(smiles_list: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    rows = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        rows[i] = np.asarray(fp, dtype=np.float32)
    return rows


def default_baselines(seed: int = 42) -> dict[str, object]:
    """Return lightweight descriptor/fingerprint baselines compatible with StackingEnsembler."""
    return {
        "Ridge": Ridge(alpha=1.0),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=100, random_state=seed, n_jobs=-1),
        "GBDT": GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=seed),
    }


class BaselineFoldModel:
    """K-fold wrapper for a scikit-learn regressor on Morgan fingerprints."""

    def __init__(self, estimator, radius: int = 2, n_bits: int = 2048):
        self.estimator = estimator
        self.radius = radius
        self.n_bits = n_bits
        self.fold_models: list = []

    def fit(
        self,
        smiles_list: list[str],
        y_true: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
        out_path: Optional[str | Path] = None,
    ) -> np.ndarray:
        X = morgan_fingerprints(smiles_list, radius=self.radius, n_bits=self.n_bits)
        y = np.asarray(y_true, dtype=float).ravel()
        oof = np.zeros_like(y, dtype=float)
        self.fold_models = []
        for tr_idx, te_idx in splits:
            m = clone(self.estimator)
            m.fit(X[tr_idx], y[tr_idx])
            oof[te_idx] = np.asarray(m.predict(X[te_idx]), dtype=float).ravel()
            self.fold_models.append(m)
        if out_path is not None:
            out_file = Path(out_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self, out_file)
        return oof

    def predict(self, smiles_list: list[str]) -> np.ndarray:
        if not self.fold_models:
            raise RuntimeError("BaselineFoldModel must be fitted before predict().")
        X = morgan_fingerprints(smiles_list, radius=self.radius, n_bits=self.n_bits)
        valid = np.array([Chem.MolFromSmiles(s) is not None for s in smiles_list], dtype=bool)
        out = np.full(len(smiles_list), np.nan, dtype=float)
        if valid.any():
            preds = np.stack([m.predict(X[valid]) for m in self.fold_models], axis=0)
            out[valid] = np.mean(preds, axis=0)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BaselineFoldModel":
        return joblib.load(path)

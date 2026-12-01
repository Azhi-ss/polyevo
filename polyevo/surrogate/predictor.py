"""PolyEvo predictor adapter for MMPolymer + AGMF and optional Stacking ensembles."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class MMPolymerPredictor:
    """Inference wrapper supporting single-checkpoint, k-fold average, or stacking directories."""

    def __init__(
        self,
        models: list,
        featurizer,
        device: str = "cpu",
        batch_size: int = 64,
        scaler_mean: float = 0.0,
        scaler_std: float = 1.0,
        scalers: Optional[list[tuple[float, float]]] = None,
        stacking=None,
        baselines: Optional[dict] = None,
        nn_key: str = "MMPolymer_AGMF",
    ):
        self.models = models
        self.featurizer = featurizer
        self.device = device
        self.batch_size = batch_size
        if scalers is not None:
            if len(scalers) != len(models):
                raise ValueError("scalers length must match models length")
            self.scalers = [(float(m), float(s)) for m, s in scalers]
        else:
            self.scalers = [(float(scaler_mean), float(scaler_std)) for _ in models]
        self.stacking = stacking
        self.baselines = baselines or {}
        self.nn_key = nn_key

    def _predict_nn(self, smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        n = len(smiles_list)
        if n == 0:
            return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

        features = []
        valid_idx = []
        for idx, smi in enumerate(smiles_list):
            try:
                features.append(self.featurizer.featurize_one(smi))
                valid_idx.append(idx)
            except Exception:
                continue

        mean_out = np.full(n, np.nan, dtype=float)
        std_out = np.full(n, np.nan, dtype=float)
        if not valid_idx:
            return mean_out, std_out

        fold_preds = []
        with torch.no_grad():
            for model, (s_mean, s_std) in zip(self.models, self.scalers):
                preds_valid = []
                for start in range(0, len(features), self.batch_size):
                    chunk = [(f, 0.0) for f in features[start : start + self.batch_size]]
                    batch, _ = model.batch_collate_fn(chunk)
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    out = model(**batch).detach().cpu().numpy().reshape(-1)
                    preds_valid.append(out * s_std + s_mean)
                fold_preds.append(np.concatenate(preds_valid, axis=0))

        stacked = np.stack(fold_preds, axis=0)
        mean_out[valid_idx] = np.mean(stacked, axis=0)
        std_out[valid_idx] = np.std(stacked, axis=0)
        return mean_out, std_out

    def predict_with_uncertainty(self, smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        nn_mean, nn_std = self._predict_nn(smiles_list)
        if self.stacking is None:
            return nn_mean, nn_std

        base_preds = {self.nn_key: nn_mean}
        for name, model in self.baselines.items():
            base_preds[name] = model.predict(smiles_list)

        valid = np.ones(len(smiles_list), dtype=bool)
        for k in self.stacking.selected_keys:
            valid &= ~np.isnan(base_preds[k])

        mean_out = np.full(len(smiles_list), np.nan, dtype=float)
        std_out = np.full(len(smiles_list), np.nan, dtype=float)
        if valid.any():
            sub_preds = {k: base_preds[k][valid] for k in self.stacking.selected_keys}
            s_mean, s_std = self.stacking.predict(sub_preds)
            mean_out[valid] = s_mean
            std_out[valid] = s_std
        return mean_out, std_out

    def predict(self, smiles_list: list[str]) -> np.ndarray:
        mean, _ = self.predict_with_uncertainty(smiles_list)
        return mean


def _load_single_checkpoint(ckpt_path: Path, device: str, **model_kwargs):
    import torch

    from .model import MMPolymerModel

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(raw.get("model_config", {})) if isinstance(raw, dict) else {}
    # Never re-fetch pretrain_path when loading an already fine-tuned checkpoint
    cfg.pop("pretrain_path", None)
    cfg.update(model_kwargs)
    model = MMPolymerModel(**cfg)

    state = raw
    if isinstance(raw, dict):
        state = raw.get("model_state_dict", raw.get("model", raw))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    mean = raw.get("scaler_mean", 0.0) if isinstance(raw, dict) else 0.0
    std = raw.get("scaler_std", 1.0) if isinstance(raw, dict) else 1.0
    meta = raw.get("featurizer_config", {}) if isinstance(raw, dict) else {}
    return model, (float(mean), float(std)), meta


def load(
    checkpoint: str | Path,
    device: str = "cpu",
    property: Optional[str] = None,
    batch_size: int = 64,
    tokenizer_path: Optional[str | Path] = None,
    remove_hydrogen: Optional[bool] = None,
    **model_kwargs,
) -> MMPolymerPredictor:
    """Entry point invoked by ``polyevo.predictors.builtin.MMPolymer``."""
    from .baselines import BaselineFoldModel
    from .featurizer import PolymerFeaturizer
    from .stacking import StackingEnsembler

    ckpt = Path(checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {ckpt}")

    if ckpt.is_file():
        ckpt_files = [ckpt]
        stacking = None
        baselines = {}
    else:
        ckpt_files = sorted(list(ckpt.glob("model_*.pt")) + list(ckpt.glob("model_*.pth")))
        if not ckpt_files:
            raise FileNotFoundError(f"No model_*.pt(h) checkpoints found in {ckpt}")
        stacking = StackingEnsembler.load(ckpt) if (ckpt / "selected_keys.json").exists() else None
        baselines = {}
        base_dir = ckpt / "baselines"
        if base_dir.is_dir():
            for p in sorted(base_dir.glob("*.joblib")):
                baselines[p.stem] = BaselineFoldModel.load(p)

    models = []
    scalers = []
    feat_meta = {}
    for f in ckpt_files:
        m, scaler, meta = _load_single_checkpoint(f, device=device, **model_kwargs)
        models.append(m)
        scalers.append(scaler)
        if meta and not feat_meta:
            feat_meta = meta

    tok = tokenizer_path if tokenizer_path is not None else feat_meta.get("tokenizer_path")
    rem_h = remove_hydrogen if remove_hydrogen is not None else feat_meta.get("remove_hydrogen", True)
    featurizer = PolymerFeaturizer(tokenizer_path=tok, remove_hydrogen=rem_h)
    return MMPolymerPredictor(
        models=models,
        featurizer=featurizer,
        device=device,
        batch_size=batch_size,
        scalers=scalers,
        stacking=stacking,
        baselines=baselines,
    )

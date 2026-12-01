"""Five-fold cross-validation trainer and Table 1 ablation runner for MMPolymer + AGMF."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import pickle
import random
import time
from typing import Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .baselines import BaselineFoldModel, default_baselines
from .featurizer import PolymerFeaturizer
from .model import MMPolymerModel
from .stacking import StackingEnsembler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _FeatureDataset(Dataset):
    def __init__(self, features: list[dict], targets: np.ndarray):
        self.features = features
        self.targets = np.asarray(targets, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], float(self.targets[idx])


def load_csv_dataset(
    csv_path: str | Path,
    smiles_col: Optional[str] = None,
    target_col: Optional[str] = None,
) -> tuple[list[str], np.ndarray]:
    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if smiles_col is None:
            for cand in ("smiles", "psmiles", "SMILES", "P-SMILES"):
                if cand in fields:
                    smiles_col = cand
                    break
        if smiles_col is None:
            smiles_col = fields[0]
        if target_col is None:
            remaining = [c for c in fields if c != smiles_col]
            if not remaining:
                raise ValueError(f"Cannot infer target column from {fields}")
            target_col = remaining[0]

        smiles, targets = [], []
        for row in reader:
            s = (row.get(smiles_col) or "").strip()
            v = (row.get(target_col) or "").strip()
            if not s or not v:
                continue
            val = float(v)
            if math.isfinite(val):
                smiles.append(s)
                targets.append(val)
    return smiles, np.asarray(targets, dtype=np.float64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    sp = float(spearmanr(yt, yp).statistic) if len(yt) > 2 else float("nan")
    pr = float(pearsonr(yt, yp).statistic) if len(yt) > 2 else float("nan")
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "Spearman": sp, "Pearson": pr}


def build_features_cached(
    smiles: list[str],
    tokenizer_path: Optional[str | Path],
    cache_path: Optional[str | Path] = None,
    remove_hydrogen: bool = True,
    seed: int = 42,
    n_jobs: int = 16,
) -> list[dict]:
    if cache_path is not None and Path(cache_path).is_file():
        with Path(cache_path).open("rb") as f:
            cached = pickle.load(f)
        if cached.get("smiles") == smiles and cached.get("remove_hydrogen") == remove_hydrogen:
            print(f"[cache] Loaded {len(smiles)} featurized polymers from {cache_path}", flush=True)
            return cached["features"]

    t0 = time.time()
    featurizer = PolymerFeaturizer(
        tokenizer_path=tokenizer_path,
        remove_hydrogen=remove_hydrogen,
        seed=seed,
    )
    feats = featurizer.transform(smiles, n_jobs=n_jobs)
    dt = time.time() - t0
    print(f"[featurize] Built {len(feats)} polymers in {dt:.1f}s (remove_hydrogen={remove_hydrogen})", flush=True)

    if cache_path is not None:
        cpath = Path(cache_path)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        with cpath.open("wb") as f:
            pickle.dump({"smiles": smiles, "remove_hydrogen": remove_hydrogen, "features": feats}, f, protocol=4)
    return feats


def _evaluate_fold(model: MMPolymerModel, loader: DataLoader, device: str, s_mean: float, s_std: float):
    model.eval()
    preds, gates = [], []
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.no_grad():
        for batch, _ in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out, gate = model(**batch, return_gate=True)
            preds.append(out.float().cpu().numpy().reshape(-1) * s_std + s_mean)
            if gate is not None:
                gates.append(gate.float().cpu().mean(dim=-1).numpy().reshape(-1))
    pred_arr = np.concatenate(preds, axis=0)
    gate_arr = np.concatenate(gates, axis=0) if gates else np.full_like(pred_arr, np.nan)
    return pred_arr, gate_arr


def train_cv(
    smiles: list[str],
    targets: np.ndarray,
    features: list[dict],
    out_dir: str | Path,
    fusion: str = "agmf",
    pretrain_path: Optional[str | Path] = None,
    tokenizer_path: Optional[str | Path] = None,
    remove_hydrogen: bool = True,
    agmf_combine: str = "concat",
    agmf_interaction: bool = True,
    modality_dropout: float = 0.05,
    gate_warmup_epochs: int = 5,
    n_splits: int = 5,
    seed: int = 42,
    epochs: int = 100,
    patience: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    head_lr_mult: float = 3.0,
    gate_lr_mult: float = 0.5,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.06,
    clip_norm: float = 1.0,
    device: str = "cuda",
    save_checkpoints: bool = False,
    with_stacking: bool = False,
    resume: bool = True,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(kf.split(smiles))

    n = len(smiles)
    oof_pred = np.zeros(n, dtype=np.float64)
    oof_gate = np.full(n, np.nan, dtype=np.float64)
    fold_metrics_list = []
    fold_taus = []

    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    for fold, (tr_idx, va_idx) in enumerate(splits):
        fold_cache = out_path / f"fold_{fold}_oof.npz"
        ckpt_file = out_path / f"model_{fold}.pt"
        if resume and fold_cache.is_file() and (not save_checkpoints or ckpt_file.is_file()):
            saved = np.load(fold_cache)
            oof_pred[va_idx] = saved["val_pred"]
            oof_gate[va_idx] = saved["val_gate"]
            fm = compute_metrics(targets[va_idx], oof_pred[va_idx])
            fold_metrics_list.append(fm)
            fold_taus.append(float(saved["tau"]))
            print(
                f"  [fold {fold}] resumed: R2={fm['R2']:.4f} RMSE={fm['RMSE']:.4f}",
                flush=True,
            )
            continue

        set_seed(seed + fold)
        y_tr = targets[tr_idx]
        y_va = targets[va_idx]
        s_mean = float(np.mean(y_tr))
        s_std = float(np.std(y_tr))
        if s_std < 1e-8:
            s_std = 1.0
        y_tr_norm = (y_tr - s_mean) / s_std
        y_va_norm = (y_va - s_mean) / s_std

        model = MMPolymerModel(
            output_dim=1,
            fusion=fusion,
            pretrain_path=pretrain_path,
            agmf_combine=agmf_combine,
            agmf_interaction=agmf_interaction,
            modality_dropout=modality_dropout if pretrain_path is not None else 0.0,
        )
        # Re-seed before head init so `concat` and `agmf` share identical head initialization
        if model.agmf.out_dim == 1024:
            set_seed(seed + fold + 10000)
            for m_head in model.classification_head.modules():
                if isinstance(m_head, nn.Linear):
                    nn.init.normal_(m_head.weight, mean=0.0, std=0.02)
                    if m_head.bias is not None:
                        nn.init.zeros_(m_head.bias)

        if fold == 0:
            print(
                f"  [init] fusion={fusion} combine={agmf_combine} pretrain={pretrain_path is not None} "
                f"loaded_tensors={model.loaded_pretrain_tensors}",
                flush=True,
            )
        model.to(device)

        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed + fold + 20000)
        tr_ds = _FeatureDataset([features[i] for i in tr_idx], y_tr_norm)
        va_ds = _FeatureDataset([features[i] for i in va_idx], y_va_norm)
        tr_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=dl_gen,
            num_workers=0,
            pin_memory=use_amp,
            collate_fn=model.batch_collate_fn,
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=use_amp,
            collate_fn=model.batch_collate_fn,
        )

        # Differential LR: backbone vs regression head vs AGMF gate
        mult = head_lr_mult if pretrain_path is not None else 1.0
        g_mult = gate_lr_mult if pretrain_path is not None else 1.0
        backbone_params, head_params, gate_params = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("agmf."):
                gate_params.append(p)
            elif name.startswith("classification_head."):
                head_params.append(p)
            else:
                backbone_params.append(p)

        param_groups = [
            {"params": backbone_params, "lr": lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr * mult, "weight_decay": weight_decay},
        ]
        if gate_params:
            param_groups.append({"params": gate_params, "lr": lr * g_mult, "weight_decay": weight_decay})

        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.99),
            eps=1e-6,
        )

        total_steps = max(1, epochs * len(tr_loader))
        warmup_steps = int(total_steps * warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 1.0 - prog)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        loss_fn = nn.MSELoss()

        best_rmse = float("inf")
        best_pred = None
        best_gate = None
        best_state = None
        best_epoch = 0
        bad_epochs = 0
        t_fold = time.time()
        orig_mod_drop = model.agmf.modality_dropout
        do_gate_warmup = (pretrain_path is not None) and (fusion == "agmf") and (gate_warmup_epochs > 0)

        for epoch in range(1, epochs + 1):
            if do_gate_warmup:
                in_warmup = epoch <= gate_warmup_epochs
                for p in gate_params:
                    p.requires_grad = not in_warmup
                model.agmf.modality_dropout = 0.0 if in_warmup else orig_mod_drop

            model.train()
            for batch, yb in tr_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                yb = yb.to(device, non_blocking=True).view(-1, 1)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    pred = model(**batch)
                    loss = loss_fn(pred, yb)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                    optimizer.step()
                scheduler.step()

            val_pred, val_gate = _evaluate_fold(model, va_loader, device, s_mean, s_std)
            val_rmse = float(np.sqrt(mean_squared_error(y_va, val_pred)))
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_pred = val_pred
                best_gate = val_gate
                best_epoch = epoch
                bad_epochs = 0
                if save_checkpoints:
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        tau_val = (
            float(torch.exp(model.agmf.log_temp.detach().clamp(-2.3, 2.3)).item())
            if model.agmf.log_temp is not None
            else float("nan")
        )
        fold_taus.append(tau_val)
        oof_pred[va_idx] = best_pred
        oof_gate[va_idx] = best_gate
        fm = compute_metrics(y_va, best_pred)
        fold_metrics_list.append(fm)

        np.savez(
            fold_cache,
            val_idx=va_idx,
            val_pred=best_pred,
            val_gate=best_gate,
            tau=tau_val,
            best_epoch=best_epoch,
        )

        if save_checkpoints and best_state is not None:
            torch.save(
                {
                    "model_config": {
                        "output_dim": 1,
                        "fusion": fusion,
                        "agmf_combine": agmf_combine,
                        "agmf_interaction": agmf_interaction,
                        "modality_dropout": modality_dropout,
                    },
                    "featurizer_config": {
                        "tokenizer_path": str(tokenizer_path) if tokenizer_path else None,
                        "remove_hydrogen": remove_hydrogen,
                    },
                    "model_state_dict": best_state,
                    "scaler_mean": s_mean,
                    "scaler_std": s_std,
                    "best_epoch": best_epoch,
                },
                ckpt_file,
            )

        dt_f = time.time() - t_fold
        g_mean = float(np.nanmean(best_gate)) if not np.all(np.isnan(best_gate)) else float("nan")
        print(
            f"  [fold {fold}] best_ep={best_epoch} ({dt_f:.1f}s) "
            f"R2={fm['R2']:.4f} RMSE={fm['RMSE']:.4f} MAE={fm['MAE']:.4f} gate={g_mean:.3f}",
            flush=True,
        )
        del model, optimizer, scheduler, tr_loader, va_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pooled = compute_metrics(targets, oof_pred)
    fold_mean = {k: float(np.mean([m[k] for m in fold_metrics_list])) for k in pooled}
    fold_std = {k: float(np.std([m[k] for m in fold_metrics_list])) for k in pooled}

    with (out_path / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "smiles", "y_true", "y_pred", "gate_mean"])
        for i in range(n):
            writer.writerow([i, smiles[i], targets[i], oof_pred[i], oof_gate[i]])

    summary = {
        "fusion": fusion,
        "pretrained": pretrain_path is not None,
        "n_samples": n,
        "n_splits": n_splits,
        "fold_mean": fold_mean,
        "fold_std": fold_std,
        "pooled": pooled,
        "per_fold": fold_metrics_list,
        "gate_mean": float(np.nanmean(oof_gate)) if not np.all(np.isnan(oof_gate)) else None,
        "gate_std": float(np.nanstd(oof_gate)) if not np.all(np.isnan(oof_gate)) else None,
        "tau_mean": float(np.nanmean(fold_taus)) if not np.all(np.isnan(fold_taus)) else None,
    }

    if with_stacking:
        oof_dict = {"MMPolymer_AGMF": oof_pred}
        base_dir = out_path / "baselines"
        for bname, est in default_baselines(seed=seed).items():
            bm = BaselineFoldModel(est)
            oof_dict[bname] = bm.fit(
                smiles,
                targets,
                splits,
                out_path=(base_dir / f"{bname}.joblib") if save_checkpoints else None,
            )
        ens = StackingEnsembler(filter_size=1)
        stack_oof, _ = ens.fit(oof_dict, targets, splits, out_dir=out_path if save_checkpoints else None)
        stack_fold = [compute_metrics(targets[va], stack_oof[va]) for _, va in splits]
        summary["stacking"] = {
            "selected_keys": ens.selected_keys,
            "pooled": compute_metrics(targets, stack_oof),
            "fold_mean": {k: float(np.mean([m[k] for m in stack_fold])) for k in pooled},
        }

    (out_path / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MMPolymer + AGMF 5-fold CV and Table 1 ablations.")
    parser.add_argument("--csv", required=True, help="Input CSV file (e.g. data/tg.csv or data/eps_r.csv)")
    parser.add_argument("--out-dir", required=True, help="Output directory (place on shared storage)")
    parser.add_argument("--pretrain-path", default=None, help="Path to pretrained MMPolymer pretrain.pt")
    parser.add_argument("--tokenizer-path", default=None, help="Directory with vocab.json and merges.txt")
    parser.add_argument("--allow-simple-tokenizer", action="store_true")
    parser.add_argument("--cache-path", default=None, help="Path to cache featurized conformers (.pkl)")
    parser.add_argument("--smiles-col", default=None)
    parser.add_argument("--target-col", default=None)
    parser.add_argument("--fusion", choices=["agmf", "concat"], default="agmf")
    parser.add_argument("--agmf-combine", choices=["concat", "sum"], default="concat")
    parser.add_argument("--no-interaction", action="store_true")
    parser.add_argument("--modality-dropout", type=float, default=0.05)
    parser.add_argument("--gate-warmup-epochs", type=int, default=5)
    parser.add_argument("--keep-hydrogen", action="store_true")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr-mult", type=float, default=3.0)
    parser.add_argument("--gate-lr-mult", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--with-stacking", action="store_true")
    parser.add_argument("--run-ablation", action="store_true", help="Run all 3 Table 1 variants sequentially")
    args = parser.parse_args()

    if args.tokenizer_path is None and not args.allow_simple_tokenizer:
        raise ValueError("--tokenizer-path is required (pass directory containing vocab.json & merges.txt)")

    smiles, targets = load_csv_dataset(args.csv, args.smiles_col, args.target_col)
    remove_h = not args.keep_hydrogen
    out_root = Path(args.out_dir)
    cache_file = args.cache_path or str(out_root / "featurized_cache.pkl")
    features = build_features_cached(
        smiles,
        tokenizer_path=args.tokenizer_path,
        cache_path=cache_file,
        remove_hydrogen=remove_h,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )

    if args.run_ablation:
        if not args.pretrain_path:
            raise ValueError("--run-ablation requires --pretrain-path")
        variants = [
            ("without_pretraining", "agmf", None, False, False),
            ("without_agmf", "concat", args.pretrain_path, False, False),
            ("mmpolymer_agmf", "agmf", args.pretrain_path, args.save_checkpoints, args.with_stacking),
        ]
        table = {}
        for name, fus, ppath, save_ckpt, do_stack in variants:
            print(f"\n=== Running variant: {name} ===", flush=True)
            res = train_cv(
                smiles=smiles,
                targets=targets,
                features=features,
                out_dir=out_root / name,
                fusion=fus,
                pretrain_path=ppath,
                tokenizer_path=args.tokenizer_path,
                remove_hydrogen=remove_h,
                agmf_combine=args.agmf_combine,
                agmf_interaction=not args.no_interaction,
                modality_dropout=args.modality_dropout,
                gate_warmup_epochs=args.gate_warmup_epochs,
                n_splits=args.n_splits,
                seed=args.seed,
                epochs=args.epochs,
                patience=args.patience,
                batch_size=args.batch_size,
                lr=args.lr,
                head_lr_mult=args.head_lr_mult,
                gate_lr_mult=args.gate_lr_mult,
                weight_decay=args.weight_decay,
                device=args.device,
                save_checkpoints=save_ckpt,
                with_stacking=do_stack,
            )
            table[name] = res
        (out_root / "ablation_summary.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    else:
        train_cv(
            smiles=smiles,
            targets=targets,
            features=features,
            out_dir=out_root,
            fusion=args.fusion,
            pretrain_path=args.pretrain_path,
            tokenizer_path=args.tokenizer_path,
            remove_hydrogen=remove_h,
            agmf_combine=args.agmf_combine,
            agmf_interaction=not args.no_interaction,
            modality_dropout=args.modality_dropout,
            gate_warmup_epochs=args.gate_warmup_epochs,
            n_splits=args.n_splits,
            seed=args.seed,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            head_lr_mult=args.head_lr_mult,
            gate_lr_mult=args.gate_lr_mult,
            weight_decay=args.weight_decay,
            device=args.device,
            save_checkpoints=args.save_checkpoints,
            with_stacking=args.with_stacking,
        )


if __name__ == "__main__":
    main()

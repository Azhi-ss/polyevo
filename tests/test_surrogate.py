"""Tests for polyevo.surrogate (AGMF, MMPolymerModel, featurizer, stacking, predictor)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sklearn")


TINY_CFG = dict(
    output_dim=1,
    encoder_layers=1,
    encoder_embed_dim=32,
    encoder_ffn_embed_dim=64,
    encoder_attention_heads=4,
    roberta_layers=1,
    roberta_hidden_size=48,
    roberta_vocab_size=64,
)


def test_agmf_gate_and_concat_ablation():
    from polyevo.surrogate.agmf import AGMF

    h_1d = torch.randn(8, 32)
    h_3d = torch.randn(8, 32)

    gated = AGMF(dim=32, use_gate=True, combine="concat", interaction=True, modality_dropout=0.5).eval()
    fused, gate = gated(h_1d, h_3d)
    assert fused.shape == (8, 64)
    assert gate is not None and gate.shape == (8, 32)
    # Zero-initialized gate starts balanced at 0.5 -> fused == [h_1d; h_3d]
    assert torch.allclose(gate, torch.full_like(gate, 0.5))
    assert torch.allclose(fused, torch.cat((h_1d, h_3d), dim=-1))

    gated.train()
    fused_tr, gate_tr = gated(h_1d, h_3d)
    assert fused_tr.shape == (8, 64) and gate_tr.shape == (8, 32)

    sum_gated = AGMF(dim=32, use_gate=True, combine="sum").eval()
    fused_sum, _ = sum_gated(h_1d, h_3d)
    assert fused_sum.shape == (8, 32)

    concat = AGMF(dim=32, use_gate=False)
    fused_cat, gate_cat = concat(h_1d, h_3d)
    assert fused_cat.shape == (8, 64)
    assert gate_cat is None


def test_mmpolymer_model_forward_agmf_and_concat():
    from polyevo.surrogate.featurizer import PolymerFeaturizer
    from polyevo.surrogate.model import MMPolymerModel

    featurizer = PolymerFeaturizer()
    samples = [(featurizer.featurize_one(s), 1.0) for s in ["*CC(*)C", "*c1ccc(*)cc1"]]

    for fusion in ("agmf", "concat"):
        model = MMPolymerModel(fusion=fusion, **TINY_CFG).eval()
        batch, labels = model.batch_collate_fn(samples)
        assert labels.shape == (2,)
        with torch.no_grad():
            logits, gate = model(**batch, return_gate=True)
        assert logits.shape == (2, 1)
        if fusion == "agmf":
            assert gate is not None and gate.shape == (2, 32)
        else:
            assert gate is None

    model = MMPolymerModel(fusion="agmf", **TINY_CFG)
    model.freeze_backbones(True)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert not any(p.requires_grad for p in model.PretrainedModel.parameters())
    assert all(p.requires_grad for p in model.agmf.parameters())
    assert all(p.requires_grad for p in model.classification_head.parameters())


def test_stacking_ensembler_select_fit_save_load(tmp_path):
    from polyevo.surrogate.stacking import StackingEnsembler

    rng = np.random.default_rng(42)
    n = 30
    y = rng.normal(100.0, 20.0, size=n)
    oof = {
        "MMPolymer_AGMF": y + rng.normal(0, 2.0, size=n),
        "Ridge": y + rng.normal(0, 4.0, size=n),
        "BadModel": y + rng.normal(0, 50.0, size=n),
    }
    idx = np.arange(n)
    splits = [(np.setdiff1d(idx, idx[i::3]), idx[i::3]) for i in range(3)]

    ens = StackingEnsembler(filter_size=1)
    oof_pred, oof_std = ens.fit(oof, y, splits, out_dir=tmp_path)
    assert ens.selected_keys == ["MMPolymer_AGMF", "Ridge"]
    assert oof_pred.shape == (n,) and oof_std.shape == (n,)

    loaded = StackingEnsembler.load(tmp_path)
    assert loaded.selected_keys == ["MMPolymer_AGMF", "Ridge"]
    mean, std = loaded.predict({"MMPolymer_AGMF": oof["MMPolymer_AGMF"][:5], "Ridge": oof["Ridge"][:5]})
    assert mean.shape == (5,) and std.shape == (5,)


def test_predictor_single_and_stacking_dir(tmp_path):
    from sklearn.linear_model import Ridge

    from polyevo.predictors.builtin import MMPolymer
    from polyevo.surrogate.baselines import BaselineFoldModel
    from polyevo.surrogate.model import MMPolymerModel
    from polyevo.surrogate.stacking import StackingEnsembler

    # 1. Single checkpoint through polyevo's MMPolymer adapter
    ckpt_file = tmp_path / "tg.pt"
    model = MMPolymerModel(fusion="agmf", **TINY_CFG)
    torch.save(
        {
            "model_config": {"fusion": "agmf", **TINY_CFG},
            "model_state_dict": model.state_dict(),
            "scaler_mean": 150.0,
            "scaler_std": 50.0,
        },
        ckpt_file,
    )
    adapter = MMPolymer(property="Tg", checkpoint=str(ckpt_file), batch_size=2)
    out = adapter.predict(["*CC(*)C", "not_a_smiles", "*c1ccc(*)cc1"])
    assert out.shape == (3,)
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isfinite(out[2])

    # 2. Stacking directory (MMPolymer_AGMF + Ridge baseline + 2-fold Stacking)
    stack_dir = tmp_path / "tg_stack"
    stack_dir.mkdir()
    torch.save(
        {
            "model_config": {"fusion": "agmf", **TINY_CFG},
            "model_state_dict": model.state_dict(),
            "scaler_mean": 150.0,
            "scaler_std": 50.0,
        },
        stack_dir / "model_0.pt",
    )

    smiles = ["*CC(*)C", "*CC(*)CC", "*c1ccc(*)cc1", "*Oc1ccc(*)cc1", "*C(=O)c1ccc(*)cc1", "*CC(*)F"]
    y = np.array([100.0, 110.0, 220.0, 210.0, 260.0, 130.0])
    splits = [(np.array([0, 1, 2]), np.array([3, 4, 5])), (np.array([3, 4, 5]), np.array([0, 1, 2]))]

    ridge = BaselineFoldModel(Ridge(alpha=1.0))
    ridge_oof = ridge.fit(smiles, y, splits, out_path=stack_dir / "baselines" / "Ridge.joblib")

    nn_oof = y + np.array([1.0, -1.0, 2.0, -2.0, 1.5, -0.5])
    ens = StackingEnsembler(filter_size=0)
    ens.fit({"MMPolymer_AGMF": nn_oof, "Ridge": ridge_oof}, y, splits, out_dir=stack_dir)

    stacked_adapter = MMPolymer(property="Tg", checkpoint=str(stack_dir), batch_size=2)
    preds = stacked_adapter.predict(["*CC(*)C", "bad_smiles", "*c1ccc(*)cc1"])
    assert preds.shape == (3,)
    assert np.isfinite(preds[0]) and np.isnan(preds[1]) and np.isfinite(preds[2])

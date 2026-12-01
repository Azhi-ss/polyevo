"""Dual-branch 1D/3D polymer property predictor with AGMF gated fusion.

Self-contained PyTorch implementation compatible with pretrained MMPolymer
checkpoints (15-layer 3D pair-distance Transformer + 6-layer 1D RoBERTa).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaConfig, RobertaModel

from .agmf import AGMF

DICT_PATH = Path(__file__).with_name("mol.dict.txt")


class AtomDictionary:
    """Minimal atom vocabulary matching the pretrained 3D encoder dictionary."""

    def __init__(self, symbols: list[str]):
        self.symbols = list(symbols)
        self.indices = {s: i for i, s in enumerate(self.symbols)}

    @classmethod
    def load(cls, path: str | Path = DICT_PATH) -> "AtomDictionary":
        lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(lines)

    def add_symbol(self, symbol: str) -> int:
        if symbol not in self.indices:
            self.indices[symbol] = len(self.symbols)
            self.symbols.append(symbol)
        return self.indices[symbol]

    def pad(self) -> int:
        return self.indices["[PAD]"]

    def bos(self) -> int:
        return self.indices["[CLS]"]

    def eos(self) -> int:
        return self.indices["[SEP]"]

    def unk(self) -> int:
        return self.indices["[UNK]"]

    def index(self, symbol: str) -> int:
        return self.indices.get(symbol, self.unk())

    def __len__(self) -> int:
        return len(self.symbols)


def _get_activation(name: str):
    table = {
        "relu": F.relu,
        "gelu": F.gelu,
        "tanh": torch.tanh,
        "silu": F.silu,
    }
    if name not in table:
        raise ValueError(f"Unsupported activation: {name}")
    return table[name]


def _init_bert_params(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()


class NonLinearHead(nn.Module):
    """Two-layer projection head matching pretrained checkpoint parameter names."""

    def __init__(self, input_dim: int, out_dim: int, activation_fn: str = "gelu", hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or input_dim
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = _get_activation(activation_fn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.activation_fn(self.linear1(x)))


class GaussianLayer(nn.Module):
    """Gaussian basis expansion of pairwise interatomic distances."""

    def __init__(self, K: int = 128, edge_types: int = 1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

    def forward(self, x: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = (mul * x.unsqueeze(-1) + bias).expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        a = (2.0 * math.pi) ** 0.5
        out = torch.exp(-0.5 * (((x.float() - mean) / std) ** 2)) / (a * std)
        return out.type_as(self.means.weight)


class _SelfMultiheadAttention(nn.Module):
    """Pure-PyTorch multi-head self-attention with additive pair bias."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.in_proj = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.size()
        qkv = self.in_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).reshape(bsz * self.num_heads, seq_len, self.head_dim)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).reshape(bsz * self.num_heads, seq_len, self.head_dim)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).reshape(bsz * self.num_heads, seq_len, self.head_dim)

        attn_weights = torch.bmm(q * self.scaling, k.transpose(1, 2))
        if attn_bias is not None:
            attn_weights = attn_weights + attn_bias
        if padding_mask is not None:
            attn_weights = attn_weights.view(bsz, self.num_heads, seq_len, seq_len)
            attn_weights = attn_weights.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2).bool(), float("-inf"))
            attn_weights = attn_weights.view(bsz * self.num_heads, seq_len, seq_len)

        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_probs = F.dropout(attn_probs, p=self.dropout, training=self.training)
        out = torch.bmm(attn_probs, v)
        out = out.view(bsz, self.num_heads, seq_len, self.head_dim).transpose(1, 2).contiguous().view(bsz, seq_len, self.embed_dim)
        return self.out_proj(out), attn_weights


class _PairTransformerEncoderLayer(nn.Module):
    """Pre-LN/Post-LN Transformer layer with pair-bias propagation."""

    def __init__(
        self,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        attention_heads: int = 64,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        activation_fn: str = "gelu",
        post_ln: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.activation_dropout = activation_dropout
        self.activation_fn = _get_activation(activation_fn)
        self.post_ln = post_ln

        self.self_attn = _SelfMultiheadAttention(embed_dim, attention_heads, dropout=attention_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_embed_dim)
        self.fc2 = nn.Linear(ffn_embed_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        if not self.post_ln:
            x = self.self_attn_layer_norm(x)
        x, new_attn_bias = self.self_attn(x, padding_mask=padding_mask, attn_bias=attn_bias)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = residual + x
        if self.post_ln:
            x = self.self_attn_layer_norm(x)

        residual = x
        if not self.post_ln:
            x = self.final_layer_norm(x)
        x = self.activation_fn(self.fc1(x))
        x = F.dropout(x, p=self.activation_dropout, training=self.training)
        x = self.fc2(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = residual + x
        if self.post_ln:
            x = self.final_layer_norm(x)
        return x, new_attn_bias


class TransformerEncoderWithPair(nn.Module):
    """Pair-distance-aware 3D Transformer encoder (15 layers, 512 dim, 64 heads)."""

    def __init__(
        self,
        encoder_layers: int = 15,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        attention_heads: int = 64,
        emb_dropout: float = 0.1,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        max_seq_len: int = 512,
        activation_fn: str = "gelu",
        post_ln: bool = False,
    ):
        super().__init__()
        self.emb_dropout = emb_dropout
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.attention_heads = attention_heads
        self.emb_layer_norm = nn.LayerNorm(embed_dim)
        self.final_layer_norm = None if post_ln else nn.LayerNorm(embed_dim)
        self.layers = nn.ModuleList(
            [
                _PairTransformerEncoderLayer(
                    embed_dim=embed_dim,
                    ffn_embed_dim=ffn_embed_dim,
                    attention_heads=attention_heads,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    activation_dropout=activation_dropout,
                    activation_fn=activation_fn,
                    post_ln=post_ln,
                )
                for _ in range(encoder_layers)
            ]
        )

    def forward(
        self,
        emb: torch.Tensor,
        attn_mask: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = emb.size(1)
        x = F.dropout(self.emb_layer_norm(emb), p=self.emb_dropout, training=self.training)
        if padding_mask is not None:
            x = x * (1.0 - padding_mask.unsqueeze(-1).type_as(x))
            attn_mask = attn_mask.view(x.size(0), -1, seq_len, seq_len)
            attn_mask = attn_mask.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2).bool(), float("-inf"))
            attn_mask = attn_mask.view(-1, seq_len, seq_len)
            padding_mask = None

        for layer in self.layers:
            x, attn_mask = layer(x, padding_mask=padding_mask, attn_bias=attn_mask)

        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)
        return x


def _pad_1d(values: list[torch.Tensor], pad_idx: int) -> torch.Tensor:
    size = max(v.size(0) for v in values)
    res = values[0].new_full((len(values), size), pad_idx)
    for i, v in enumerate(values):
        res[i, : v.size(0)] = v
    return res


def _pad_2d(values: list[torch.Tensor], pad_idx: float | int) -> torch.Tensor:
    size = max(v.size(0) for v in values)
    res = values[0].new_full((len(values), size, size), pad_idx)
    for i, v in enumerate(values):
        n = v.size(0)
        res[i, :n, :n] = v
    return res


def _pad_coords(values: list[torch.Tensor], pad_idx: float = 0.0) -> torch.Tensor:
    size = max(v.size(0) for v in values)
    res = values[0].new_full((len(values), size, 3), pad_idx)
    for i, v in enumerate(values):
        res[i, : v.size(0), :] = v
    return res


class MMPolymerModel(nn.Module):
    """Dual-branch 1D (RoBERTa) + 3D (TransformerEncoderWithPair) polymer predictor.

    Supports all three Table 1 ablation variants via constructor arguments:
      - Full (MMPolymer + AGMF): ``fusion="agmf"``, ``pretrain_path=<ckpt>``
      - Without AGMF (concat):   ``fusion="concat"``, ``pretrain_path=<ckpt>``
      - Without pretraining:     ``fusion="agmf"``, ``pretrain_path=None``
    """

    def __init__(
        self,
        output_dim: int = 1,
        fusion: str = "agmf",
        pretrain_path: Optional[str | Path] = None,
        roberta_path: Optional[str | Path] = None,
        dict_path: str | Path = DICT_PATH,
        encoder_layers: int = 15,
        encoder_embed_dim: int = 512,
        encoder_ffn_embed_dim: int = 2048,
        encoder_attention_heads: int = 64,
        roberta_layers: int = 6,
        roberta_hidden_size: int = 768,
        roberta_vocab_size: int = 50265,
        dropout: float = 0.1,
        agmf_combine: str = "concat",
        agmf_interaction: bool = True,
        modality_dropout: float = 0.05,
    ):
        super().__init__()
        if fusion not in ("agmf", "concat"):
            raise ValueError(f"fusion must be 'agmf' or 'concat', got {fusion!r}")

        self.output_dim = output_dim
        self.fusion = fusion
        self.dictionary = AtomDictionary.load(dict_path)
        self.mask_idx = self.dictionary.add_symbol("[MASK]")
        self.padding_idx = self.dictionary.pad()

        # 3D geometric branch
        self.embed_tokens = nn.Embedding(len(self.dictionary), encoder_embed_dim, self.padding_idx)
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=encoder_layers,
            embed_dim=encoder_embed_dim,
            ffn_embed_dim=encoder_ffn_embed_dim,
            attention_heads=encoder_attention_heads,
            emb_dropout=dropout,
            dropout=dropout,
            attention_dropout=dropout,
            activation_dropout=0.0,
            max_seq_len=512,
            activation_fn="gelu",
        )
        K = 128
        n_edge_type = len(self.dictionary) * len(self.dictionary)
        self.gbf = GaussianLayer(K, n_edge_type)
        self.gbf_proj = NonLinearHead(K, encoder_attention_heads, "gelu")

        # 1D sequence branch (RoBERTa) — build random-init skeleton first so _init_bert_params
        # never clobbers weights loaded from roberta_path or pretrain_path.
        cfg = RobertaConfig(
            vocab_size=roberta_vocab_size,
            hidden_size=roberta_hidden_size,
            num_hidden_layers=roberta_layers,
            num_attention_heads=12,
            intermediate_size=roberta_hidden_size * 4,
            max_position_embeddings=514,
            type_vocab_size=1,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        self.PretrainedModel = RobertaModel(cfg)

        # Shared latent projections (matching pretrained checkpoint names)
        seq_in_dim = self.PretrainedModel.config.hidden_size
        self.seq_layer = NonLinearHead(seq_in_dim, encoder_embed_dim, "gelu")
        self.space_layer = NonLinearHead(encoder_embed_dim, encoder_embed_dim, "gelu")

        # Multimodal fusion (AGMF or concat ablation)
        self.agmf = AGMF(
            dim=encoder_embed_dim,
            use_gate=(fusion == "agmf"),
            combine=agmf_combine,
            interaction=agmf_interaction,
            modality_dropout=modality_dropout,
        )
        head_in = self.agmf.out_dim
        self.classification_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, head_in),
            nn.SiLU(),
            nn.Linear(head_in, output_dim),
        )

        # Initialize scratch weights BEFORE loading any pretrained checkpoints
        self.apply(_init_bert_params)
        self.agmf.reset_gate_parameters()

        if roberta_path is not None:
            self.PretrainedModel = RobertaModel.from_pretrained(str(roberta_path))
            self.PretrainedModel.config.hidden_dropout_prob = dropout
            self.PretrainedModel.config.attention_probs_dropout_prob = dropout

        self.loaded_pretrain_tensors = 0
        if pretrain_path is not None:
            self.loaded_pretrain_tensors = self.load_pretrained_weights(pretrain_path)

    def load_pretrained_weights(self, path: str | Path) -> int:
        state_dict = torch.load(str(path), map_location="cpu", weights_only=False)
        if "model" in state_dict:
            state_dict = state_dict["model"]
        elif "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        # Drop head weights if shapes differ (e.g. 1024 concat -> 512 AGMF)
        own = self.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        self.load_state_dict(filtered, strict=False)
        return len(filtered)

    def freeze_backbones(self, freeze: bool = True) -> None:
        """Optionally freeze 1D/3D encoders for two-stage gate-only training."""
        for module in (self.embed_tokens, self.encoder, self.gbf, self.gbf_proj, self.PretrainedModel):
            for p in module.parameters():
                p.requires_grad = not freeze

    def forward(
        self,
        src_tokens: torch.Tensor,
        src_distance: torch.Tensor,
        src_coord: torch.Tensor,
        src_edge_type: torch.Tensor,
        src_input_ids: torch.Tensor,
        src_attention_mask: torch.Tensor,
        return_gate: bool = False,
        **kwargs,
    ):
        padding_mask = src_tokens.eq(self.padding_idx)
        if not padding_mask.any():
            padding_mask = None

        x = self.embed_tokens(src_tokens)
        n_node = src_distance.size(-1)
        gbf_feature = self.gbf(src_distance, src_edge_type)
        graph_attn_bias = self.gbf_proj(gbf_feature).permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
        encoder_rep = self.encoder(x, attn_mask=graph_attn_bias, padding_mask=padding_mask)

        seq_rep = self.PretrainedModel(input_ids=src_input_ids, attention_mask=src_attention_mask).last_hidden_state
        h_1d = self.seq_layer(seq_rep)[:, 0, :]
        h_3d = self.space_layer(encoder_rep)[:, 0, :]

        fused, gate = self.agmf(h_1d, h_3d)
        logits = self.classification_head(fused)
        if return_gate:
            return logits, gate
        return logits

    def batch_collate_fn(self, samples):
        batch = {}
        keys = samples[0][0].keys()
        for k in keys:
            if k == "src_coord":
                v = _pad_coords([torch.as_tensor(s[0][k], dtype=torch.float32) for s in samples], pad_idx=0.0)
            elif k == "src_edge_type":
                v = _pad_2d([torch.as_tensor(s[0][k], dtype=torch.long) for s in samples], pad_idx=self.padding_idx)
            elif k == "src_distance":
                v = _pad_2d([torch.as_tensor(s[0][k], dtype=torch.float32) for s in samples], pad_idx=0.0)
            elif k == "src_tokens":
                v = _pad_1d([torch.as_tensor(s[0][k], dtype=torch.long) for s in samples], pad_idx=self.padding_idx)
            elif k == "src_input_ids":
                v = _pad_1d([torch.as_tensor(s[0][k], dtype=torch.long) for s in samples], pad_idx=1)
            elif k == "src_attention_mask":
                v = _pad_1d([torch.as_tensor(s[0][k], dtype=torch.long) for s in samples], pad_idx=0)
            else:
                continue
            batch[k] = v
        labels = torch.as_tensor([s[1] for s in samples], dtype=torch.float32)
        return batch, labels

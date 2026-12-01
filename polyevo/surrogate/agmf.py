"""Adaptive Gated Multimodal Fusion (AGMF) with budget-conserving dual-stream gating."""

from __future__ import annotations

import torch
import torch.nn as nn


class AGMF(nn.Module):
    """Sample-adaptive cross-modal gated fusion of aligned 1D and 3D embeddings.

    Design properties:
      1. Cross-modal interaction input ``LN([h_1D; h_3D; h_1D * h_3D; |h_1D - h_3D|])``
         mapped directly via ``Linear(4*d, d)`` (avoiding two-layer zero-init saddle points)
         with learnable temperature ``tau = exp(log_temp)``.
      2. Budget-conserving dual-stream fusion (default ``combine="concat"``):
             h_fused = [2 * g * h_1D ; 2 * (1 - g) * h_3D]   (dim = 2 * d)
         Initialized at ``W_g = 0, b_g = 0`` so ``g = 0.5`` at step 0 (matching
         ``[h_1D; h_3D]`` capacity while receiving immediate first-order gradients).
         Setting ``combine="sum"`` recovers ``g * h_1D + (1 - g) * h_3D`` (dim = d).
      3. Training-time Modality Dropout preventing modality laziness.

    When ``use_gate=False``, outputs ``[h_1D; h_3D]`` directly (``Without AGMF`` ablation).
    """

    def __init__(
        self,
        dim: int = 512,
        use_gate: bool = True,
        combine: str = "concat",
        interaction: bool = True,
        modality_dropout: float = 0.05,
        dropout: float = 0.0,
    ):
        super().__init__()
        if combine not in ("concat", "sum"):
            raise ValueError(f"combine must be 'concat' or 'sum', got {combine!r}")
        self.dim = dim
        self.use_gate = use_gate
        self.combine = combine
        self.interaction = interaction
        self.modality_dropout = float(modality_dropout)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if use_gate:
            gate_in = dim * 4 if interaction else dim * 2
            self.gate_norm = nn.LayerNorm(gate_in)
            self.gate_proj = nn.Linear(gate_in, dim)
            self.log_temp = nn.Parameter(torch.zeros(1))
            self.out_dim = dim * 2 if combine == "concat" else dim
            self.reset_gate_parameters()
        else:
            self.gate_norm = None
            self.gate_proj = None
            self.log_temp = None
            self.out_dim = dim * 2

    def reset_gate_parameters(self) -> None:
        if self.gate_proj is not None:
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)
        if self.log_temp is not None:
            nn.init.zeros_(self.log_temp)

    def forward(
        self, h_1d: torch.Tensor, h_3d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.use_gate:
            return self.dropout(torch.cat((h_1d, h_3d), dim=-1)), None

        if self.interaction:
            gate_input = torch.cat((h_1d, h_3d, h_1d * h_3d, (h_1d - h_3d).abs()), dim=-1)
        else:
            gate_input = torch.cat((h_1d, h_3d), dim=-1)

        tau = torch.exp(self.log_temp.clamp(-2.3, 2.3))
        gate = torch.sigmoid(self.gate_proj(self.gate_norm(gate_input)) / tau)

        if self.training and self.modality_dropout > 0.0:
            bsz = gate.size(0)
            r = torch.rand((bsz, 1), device=gate.device, dtype=gate.dtype)
            half = 0.5 * self.modality_dropout
            only_1d = r < half
            only_3d = (r >= half) & (r < self.modality_dropout)
            gate = torch.where(only_1d, torch.ones_like(gate), gate)
            gate = torch.where(only_3d, torch.zeros_like(gate), gate)

        if self.combine == "concat":
            fused = torch.cat((2.0 * gate * h_1d, 2.0 * (1.0 - gate) * h_3d), dim=-1)
        else:
            fused = gate * h_1d + (1.0 - gate) * h_3d
        return self.dropout(fused), gate

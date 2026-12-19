"""1-layer ReLU Transformer for modular addition (Nanda et al., 2023).

Implements the model / cache / interventions / checkpoint contract in
docs/接口契约.md.  Key names of ``state_dict`` are fixed:

    tok_emb.weight   (p+1, d_model)
    pos_emb.weight   (3, d_model)
    qkv.weight       (3*d_model, d_model)
    attn_out.weight  (d_model, d_model)
    mlp_in.weight    (d_mlp, d_model)
    mlp_out.weight   (d_model, d_mlp)
    unembed.weight   (p, d_model)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModAddConfig:
    p: int = 113
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    seq_len: int = 3
    attention_scale: bool = True

    def __post_init__(self) -> None:
        if self.p < 2:
            raise ValueError("p must be >= 2")
        if self.d_model <= 0 or self.d_mlp <= 0 or self.n_heads <= 0:
            raise ValueError("d_model, d_mlp and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.seq_len != 3:
            raise ValueError("seq_len must be 3 (input is `a b =`)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModAddTransformer(nn.Module):
    def __init__(self, config: ModAddConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.p + 1, config.d_model)
        self.pos_emb = nn.Embedding(config.seq_len, config.d_model)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.attn_out = nn.Linear(config.d_model, config.d_model, bias=False)
        self.mlp_in = nn.Linear(config.d_model, config.d_mlp, bias=False)
        self.mlp_out = nn.Linear(config.d_mlp, config.d_model, bias=False)
        self.unembed = nn.Linear(config.d_model, config.p, bias=False)
        self.head_dim = config.d_model // config.n_heads
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(config.seq_len, config.seq_len, dtype=torch.bool), diagonal=1),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        d = self.config.d_model
        nn.init.normal_(self.tok_emb.weight, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.pos_emb.weight, std=1.0 / math.sqrt(d))
        for layer in (self.qkv, self.attn_out, self.mlp_in, self.mlp_out, self.unembed):
            nn.init.normal_(layer.weight, std=1.0 / math.sqrt(layer.in_features))

    @staticmethod
    def _apply_intervention(
        interventions: Mapping[str, Callable[[torch.Tensor], torch.Tensor]] | None,
        name: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        if interventions is None:
            return tensor
        fn = interventions.get(name)
        return tensor if fn is None else fn(tensor)

    def forward(
        self,
        tokens: torch.Tensor,
        return_cache: bool = False,
        interventions: Mapping[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.dim() != 2:
            raise ValueError(f"tokens must be (B, {self.config.seq_len}), got shape {tuple(tokens.shape)}")
        if tokens.dtype not in (torch.long, torch.int, torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"tokens must have integer dtype, got {tokens.dtype}")
        b, t = tokens.shape
        if t != self.config.seq_len:
            raise ValueError(f"expected seq_len={self.config.seq_len}, got {t}")

        pos = torch.arange(t, device=tokens.device)
        h = self.tok_emb(tokens) + self.pos_emb(pos)
        h = self._apply_intervention(interventions, "h0", h)

        qkv = self._apply_intervention(interventions, "qkv", self.qkv(h))
        qkv = qkv.reshape(b, t, 3, self.config.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        scores = q @ k.transpose(-2, -1)
        if self.config.attention_scale:
            scores = scores / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:t, :t], float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self._apply_intervention(interventions, "attn_weights", attn_weights)

        head_outputs = (attn_weights @ v).transpose(1, 2)  # (B, T, H, d_head)
        head_outputs = self._apply_intervention(interventions, "head_outputs", head_outputs)
        z = head_outputs.reshape(b, t, self.config.d_model)

        attn_out = self._apply_intervention(interventions, "attn_out", self.attn_out(z))
        h_attn = self._apply_intervention(interventions, "h_attn", h + attn_out)

        mlp_pre = self._apply_intervention(interventions, "mlp_pre", self.mlp_in(h_attn))
        mlp_act = self._apply_intervention(interventions, "mlp_act", F.relu(mlp_pre))
        mlp_out = self._apply_intervention(interventions, "mlp_out", self.mlp_out(mlp_act))
        h_final = self._apply_intervention(interventions, "h_final", h_attn + mlp_out)

        logits = self._apply_intervention(interventions, "logits", self.unembed(h_final))
        out = logits[:, self.config.seq_len - 1, :]
        if not return_cache:
            return out
        cache = {
            "h0": h,
            "attn_weights": attn_weights,
            "head_outputs": head_outputs,
            "attn_out": attn_out,
            "h_attn": h_attn,
            "mlp_pre": mlp_pre,
            "mlp_act": mlp_act,
            "mlp_out": mlp_out,
            "h_final": h_final,
            "logits": logits,
        }
        return out, cache


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ModAddTransformer, dict[str, Any]]:
    """Load a checkpoint saved by src/train.py and return (model, checkpoint)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = ModAddTransformer(ModAddConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def build_model_from_config(model_config: Mapping[str, Any]) -> ModAddTransformer:
    return ModAddTransformer(ModAddConfig(**dict(model_config)))

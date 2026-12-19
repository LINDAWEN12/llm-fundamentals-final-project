"""A tiny contract-conformant model used only by tests.

This is deliberately kept under tests/ and is **not** a substitute for A's
`src/model.py`.  It exists so C's intervention and causal scripts can be tested
before A's implementation is available.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModAddConfig:
    p: int = 7
    d_model: int = 16
    n_heads: int = 2
    d_mlp: int = 32
    seq_len: int = 3
    attention_scale: bool = True

    def __post_init__(self) -> None:
        if self.p < 2:
            raise ValueError("p must be >= 2")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.seq_len != 3:
            raise ValueError("seq_len must be 3")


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
        x: torch.Tensor,
        return_cache: bool = False,
        interventions: Mapping[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        b, t = x.shape
        if t != self.config.seq_len:
            raise ValueError(f"expected seq_len={self.config.seq_len}, got {t}")

        pos = torch.arange(t, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h = self._apply_intervention(interventions, "h0", h)

        qkv = self._apply_intervention(interventions, "qkv", self.qkv(h))
        qkv = qkv.reshape(b, t, 3, self.config.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        scores = q @ k.transpose(-2, -1)
        if self.config.attention_scale:
            scores = scores / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.causal_mask[:t, :t], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self._apply_intervention(interventions, "attn_weights", attn)

        head_outputs = (attn @ v).transpose(1, 2)  # (B, T, H, D_head)
        head_outputs = self._apply_intervention(interventions, "head_outputs", head_outputs)
        z = head_outputs.reshape(b, t, self.config.d_model)

        attn_out = self._apply_intervention(interventions, "attn_out", self.attn_out(z))
        h_attn = self._apply_intervention(interventions, "h_attn", h + attn_out)

        mlp_pre = self._apply_intervention(interventions, "mlp_pre", self.mlp_in(h_attn))
        mlp_act = self._apply_intervention(interventions, "mlp_act", F.relu(mlp_pre))
        mlp_out = self._apply_intervention(interventions, "mlp_out", self.mlp_out(mlp_act))
        h_final = self._apply_intervention(interventions, "h_final", h_attn + mlp_out)

        logits = self._apply_intervention(interventions, "logits", self.unembed(h_final))
        out = logits[:, -1, :]
        if not return_cache:
            return out
        cache = {
            "h0": h,
            "attn_weights": attn,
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


def build_all_pairs(p: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    y = (a + b) % p
    return x.to(device), y.to(device)


def make_split(p: int, train_fraction: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(p * p * train_fraction)
    return perm[:n_train].numpy(), perm[n_train:].numpy()


def save_split(path: str | Path, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    np.savez(path, train_idx=train_idx.astype(np.int64), test_idx=test_idx.astype(np.int64))


def save_checkpoint(
    path: str | Path,
    model: ModAddTransformer,
    epoch: int = 0,
    train_config: dict[str, Any] | None = None,
) -> None:
    checkpoint = {
        "epoch": int(epoch),
        "p": int(model.config.p),
        "model_config": asdict(model.config),
        "train_config": train_config
        or {"seed": 0, "train_fraction": 0.5, "label_mode": "clean"},
        "model_state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ModAddTransformer, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = ModAddTransformer(ModAddConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


"""Causal interventions for the modular-addition model.

Conventions follow docs/接口契约.md:
- model(x) -> (B, p) logits at the "=" position;
- model(x, return_cache=True) -> (logits, cache);
- model(x, interventions={site: callable}) applies an intervention at a cache site.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SITE_COMPONENTS = ("h0", "attn_out", "h_attn", "mlp_act", "mlp_out", "h_final")


# --------------------------------------------------------------------------- #
# Data helpers (deterministic, matching the contract's row-major ordering)
# --------------------------------------------------------------------------- #

def build_all_pairs(p: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    y = (a + b) % p
    return x.to(device), y.to(device)


def load_split_indices(path: str, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    arrays = np.load(path)
    train_idx = torch.as_tensor(arrays["train_idx"], dtype=torch.long, device=device)
    test_idx = torch.as_tensor(arrays["test_idx"], dtype=torch.long, device=device)
    return train_idx, test_idx


def split_tensors(
    p: int,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    all_x, all_y = build_all_pairs(p, device)
    train_idx = train_idx.to(device=device, dtype=torch.long)
    test_idx = test_idx.to(device=device, dtype=torch.long)
    return {
        "all_x": all_x,
        "all_y": all_y,
        "train_x": all_x[train_idx],
        "train_y": all_y[train_idx],
        "test_x": all_x[test_idx],
        "test_y": all_y[test_idx],
        "train_idx": train_idx,
        "test_idx": test_idx,
    }


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    labels = labels.to(logits.device)
    loss = F.cross_entropy(logits, labels).item()
    acc = (logits.argmax(dim=-1) == labels).float().mean().item()
    correct = logits.gather(1, labels[:, None]).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, labels[:, None], float("-inf"))
    best_other = masked.max(dim=1).values
    margin = (correct - best_other).mean().item()
    return {
        "loss": loss,
        "accuracy": acc,
        "mean_correct_logit": correct.mean().item(),
        "mean_margin": margin,
        "n": int(labels.numel()),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    interventions: Mapping[str, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    max_samples: int | None = None,
) -> dict[str, float]:
    if max_samples is not None:
        x = x[:max_samples]
        y = y[:max_samples]
    was_training = model.training
    model.eval()
    logits = model(x, interventions=interventions)
    result = metrics_from_logits(logits, y)
    if was_training:
        model.train()
    return result


# --------------------------------------------------------------------------- #
# Ablation
# --------------------------------------------------------------------------- #

def _zero_head(head: int) -> Callable[[torch.Tensor], torch.Tensor]:
    def fn(tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clone()
        out[:, :, head, :] = 0
        return out

    return fn


def _zero_neurons(indices: int | Sequence[int]) -> Callable[[torch.Tensor], torch.Tensor]:
    if isinstance(indices, int):
        indices = [indices]
    idx = list(indices)

    def fn(tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clone()
        out[..., idx] = 0
        return out

    return fn


def _zero_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(tensor)


def ablation_interventions(
    component: str,
    index: int | Sequence[int] | None = None,
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    if component == "head":
        if not isinstance(index, int):
            raise ValueError("head ablation requires an integer head index")
        return {"head_outputs": _zero_head(index)}
    if component == "mlp_neuron":
        if index is None:
            raise ValueError("neuron ablation requires an index")
        return {"mlp_act": _zero_neurons(index)}
    if component == "attention":
        return {"attn_out": _zero_tensor}
    if component == "mlp":
        return {"mlp_out": _zero_tensor}
    raise ValueError(f"Unknown ablation component: {component}")


def _index_label(index: Any) -> str:
    if index is None:
        return "all"
    if isinstance(index, (list, tuple)):
        return ",".join(str(i) for i in index)
    return str(index)


def ablation_metrics(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    component: str,
    index: int | Sequence[int] | None = None,
    baseline: dict[str, float] | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    if baseline is None:
        baseline = evaluate(model, x, y)
    ablated = evaluate(model, x, y, interventions=ablation_interventions(component, index))
    return {
        "component": component,
        "index": label if label is not None else _index_label(index),
        "baseline": baseline,
        "ablated": ablated,
        "delta_loss": ablated["loss"] - baseline["loss"],
        "delta_accuracy": ablated["accuracy"] - baseline["accuracy"],
    }


def ablation_rows(result: Mapping[str, Any], eval_split: str = "test") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric, baseline_key, ablated_key, delta_key in (
        ("loss", "loss", "loss", "delta_loss"),
        ("accuracy", "accuracy", "accuracy", "delta_accuracy"),
    ):
        rows.append(
            {
                "component": result["component"],
                "index": result["index"],
                "eval_split": eval_split,
                "metric": metric,
                "baseline": float(result["baseline"][baseline_key]),
                "ablated": float(result["ablated"][ablated_key]),
                "delta": float(result[delta_key]),
            }
        )
    return rows


def head_ablation_table(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    baseline: dict[str, float] | None = None,
    eval_split: str = "test",
) -> list[dict[str, Any]]:
    if baseline is None:
        baseline = evaluate(model, x, y)
    n_heads = int(model.config.n_heads)
    rows: list[dict[str, Any]] = []
    for head in range(n_heads):
        result = ablation_metrics(model, x, y, "head", head, baseline=baseline)
        rows.extend(ablation_rows(result, eval_split=eval_split))
    return rows


def neuron_ablation_table(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    neuron_indices: Iterable[int] | None = None,
    baseline: dict[str, float] | None = None,
    eval_split: str = "test",
) -> list[dict[str, Any]]:
    if baseline is None:
        baseline = evaluate(model, x, y)
    d_mlp = int(model.config.d_mlp)
    if neuron_indices is None:
        neuron_indices = range(d_mlp)
    rows: list[dict[str, Any]] = []
    for neuron in neuron_indices:
        neuron = int(neuron)
        if not 0 <= neuron < d_mlp:
            raise ValueError(f"neuron index out of range: {neuron}")
        result = ablation_metrics(model, x, y, "mlp_neuron", neuron, baseline=baseline)
        rows.extend(ablation_rows(result, eval_split=eval_split))
    return rows


def component_ablation_table(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    baseline: dict[str, float] | None = None,
    eval_split: str = "test",
) -> list[dict[str, Any]]:
    if baseline is None:
        baseline = evaluate(model, x, y)
    rows: list[dict[str, Any]] = []
    for component in ("attention", "mlp"):
        result = ablation_metrics(model, x, y, component, baseline=baseline)
        rows.extend(ablation_rows(result, eval_split=eval_split))
    return rows


# --------------------------------------------------------------------------- #
# Fourier-space causal ablation (on logits; key frequencies come from B)
# --------------------------------------------------------------------------- #

def _diagonal_key_mask(p: int, key_frequencies: Iterable[int]) -> torch.Tensor:
    mask = torch.zeros(p, p, dtype=torch.bool)
    for k in key_frequencies:
        k = int(k)
        if not 1 <= k < p:
            raise ValueError(f"frequency out of range: {k}")
        mask[k, k] = True
        mask[(p - k) % p, (p - k) % p] = True
    return mask


def apply_fourier_mask(
    logits: torch.Tensor,
    p: int,
    key_frequencies: Iterable[int],
    mode: str,
) -> torch.Tensor:
    """Keep/remove key a+b frequencies in the logits' 2D Fourier transform.

    mode="restricted": keep the input-mean part plus key diagonal modes.
    mode="excluded": remove key diagonal modes but keep the mean and all others.
    """
    original_shape = logits.shape
    if logits.dim() == 2:
        if logits.shape[0] != p * p:
            raise ValueError("flattened logits must have p*p rows")
        grid = logits.reshape(p, p, p)
    elif logits.dim() == 3 and logits.shape[:2] == (p, p):
        grid = logits
    else:
        raise ValueError("logits must be (p,p,p) or (p*p,p)")

    key_mask = _diagonal_key_mask(p, key_frequencies).to(grid.device)
    if mode == "restricted":
        mask = key_mask.clone()
        mask[0, 0] = True
    elif mode == "excluded":
        mask = ~key_mask
        mask[0, 0] = True
    else:
        raise ValueError("mode must be 'restricted' or 'excluded'")

    mean = grid.mean(dim=(0, 1), keepdim=True)
    spectrum = torch.fft.fft2(grid - mean, dim=(0, 1))
    rebuilt = torch.fft.ifft2(spectrum * mask[:, :, None], dim=(0, 1)).real + mean
    return rebuilt.reshape(original_shape)


@torch.no_grad()
def fourier_ablation_metrics(
    model: torch.nn.Module,
    p: int,
    key_frequencies: Iterable[int],
    eval_idx: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, dict[str, float]]:
    """Evaluate restricted/excluded logits on eval_idx (default: all pairs)."""
    all_x, all_y = build_all_pairs(p, device)
    was_training = model.training
    model.eval()
    logits = model(all_x)
    if was_training:
        model.train()
    grid = logits.reshape(p, p, p)
    if eval_idx is None:
        idx = torch.arange(p * p, device=device)
    else:
        idx = eval_idx.to(device=device, dtype=torch.long)

    result = {"baseline": metrics_from_logits(logits[idx], all_y[idx])}
    for mode in ("restricted", "excluded"):
        ablated = apply_fourier_mask(grid, p, key_frequencies, mode).reshape(p * p, p)
        result[mode] = metrics_from_logits(ablated[idx], all_y[idx])
    return result


# --------------------------------------------------------------------------- #
# Activation patching
# --------------------------------------------------------------------------- #

def positions_to_indices(positions: str | int | Sequence[int], seq_len: int = 3) -> list[int]:
    if isinstance(positions, int):
        indices = [positions]
    elif isinstance(positions, str):
        text = positions.strip().lower()
        if text == "last":
            indices = [seq_len - 1]
        elif text == "all":
            indices = list(range(seq_len))
        elif text == "first":
            indices = [0]
        else:
            indices = [int(part) for part in text.split(",") if part.strip()]
    else:
        indices = [int(i) for i in positions]
    if any(not 0 <= i < seq_len for i in indices):
        raise ValueError(f"position out of range: {positions}")
    return indices


def make_corrupt_pairs(
    clean_x: torch.Tensor,
    clean_y: torch.Tensor,
    p: int,
    offset: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    corrupt_x = clean_x.clone()
    corrupt_x[:, 1] = (corrupt_x[:, 1] + offset) % p
    corrupt_y = (corrupt_x[:, 0] + corrupt_x[:, 1]) % p
    return corrupt_x, corrupt_y


def _replace_positions(clean_tensor: torch.Tensor, positions: Sequence[int]) -> Callable[[torch.Tensor], torch.Tensor]:
    positions = list(positions)

    def fn(current: torch.Tensor) -> torch.Tensor:
        out = current.clone()
        out[:, positions] = clean_tensor[:, positions]
        return out

    return fn


def _replace_head_positions(
    clean_tensor: torch.Tensor,
    head: int,
    positions: Sequence[int],
) -> Callable[[torch.Tensor], torch.Tensor]:
    positions = list(positions)

    def fn(current: torch.Tensor) -> torch.Tensor:
        out = current.clone()
        out[:, positions, head, :] = clean_tensor[:, positions, head, :]
        return out

    return fn


@torch.no_grad()
def _clean_cache(model: torch.nn.Module, clean_x: torch.Tensor) -> dict[str, torch.Tensor]:
    was_training = model.training
    model.eval()
    _, cache = model(clean_x, return_cache=True)
    if was_training:
        model.train()
    return cache


def activation_patching_metrics(
    model: torch.nn.Module,
    clean_x: torch.Tensor,
    clean_y: torch.Tensor,
    corrupt_x: torch.Tensor,
    component: str = "attn_out",
    positions: str | int | Sequence[int] = "last",
    head: int | None = None,
    clean_metrics: dict[str, float] | None = None,
    corrupt_metrics: dict[str, float] | None = None,
    clean_cache: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    if clean_metrics is None:
        clean_metrics = evaluate(model, clean_x, clean_y)
    if corrupt_metrics is None:
        corrupt_metrics = evaluate(model, corrupt_x, clean_y)
    if clean_cache is None:
        clean_cache = _clean_cache(model, clean_x)

    pos = positions_to_indices(positions, seq_len=int(clean_x.shape[1]))
    if component == "head_outputs":
        if head is None:
            raise ValueError("head_outputs patching requires a head index")
        intervention = {component: _replace_head_positions(clean_cache[component], head, pos)}
        index_label = str(head)
    else:
        intervention = {component: _replace_positions(clean_cache[component], pos)}
        index_label = _index_label(head) if head is not None else "all"

    patched = evaluate(model, corrupt_x, clean_y, interventions=intervention)
    return {
        "component": component,
        "index": index_label,
        "positions": positions,
        "clean": clean_metrics,
        "corrupt": corrupt_metrics,
        "patched": patched,
        "effect_loss": corrupt_metrics["loss"] - patched["loss"],
        # Accuracy is higher for a recovered run, so its recovery sign is reversed.
        "effect_accuracy": patched["accuracy"] - corrupt_metrics["accuracy"],
    }


def patching_row(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "component": result["component"],
        "index": result["index"],
        "positions": result["positions"],
        "clean_loss": float(result["clean"]["loss"]),
        "corrupt_loss": float(result["corrupt"]["loss"]),
        "patched_loss": float(result["patched"]["loss"]),
        "clean_acc": float(result["clean"]["accuracy"]),
        "corrupt_acc": float(result["corrupt"]["accuracy"]),
        "patched_acc": float(result["patched"]["accuracy"]),
        "effect": float(result["effect_loss"]),
        "effect_loss": float(result["effect_loss"]),
        "effect_accuracy": float(result["effect_accuracy"]),
    }


def activation_patching_table(
    model: torch.nn.Module,
    clean_x: torch.Tensor,
    clean_y: torch.Tensor,
    corrupt_x: torch.Tensor | None = None,
    components: Sequence[str] | None = None,
    positions: Sequence[str] = ("last", "all"),
    include_heads: bool = True,
) -> list[dict[str, Any]]:
    if corrupt_x is None:
        corrupt_x, _ = make_corrupt_pairs(clean_x, clean_y, int(model.config.p))
    if components is None:
        components = list(SITE_COMPONENTS)
    clean_metrics = evaluate(model, clean_x, clean_y)
    corrupt_metrics = evaluate(model, corrupt_x, clean_y)
    cache = _clean_cache(model, clean_x)

    rows: list[dict[str, Any]] = []
    for component in components:
        for pos in positions:
            result = activation_patching_metrics(
                model,
                clean_x,
                clean_y,
                corrupt_x,
                component=component,
                positions=pos,
                clean_metrics=clean_metrics,
                corrupt_metrics=corrupt_metrics,
                clean_cache=cache,
            )
            rows.append(patching_row(result))
    if include_heads:
        n_heads = int(model.config.n_heads)
        for head in range(n_heads):
            result = activation_patching_metrics(
                model,
                clean_x,
                clean_y,
                corrupt_x,
                component="head_outputs",
                positions="last",
                head=head,
                clean_metrics=clean_metrics,
                corrupt_metrics=corrupt_metrics,
                clean_cache=cache,
            )
            rows.append(patching_row(result))
    return rows

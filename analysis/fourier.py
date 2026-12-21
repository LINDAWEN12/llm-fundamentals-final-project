"""Fourier analysis, progress measures and circuit localization (role B).

Implements the analysis conventions from Nanda et al. (2023) on top of the
model / checkpoint / split contract in docs/接口契约.md:

- real orthonormal Fourier basis on Z_p (frequencies 1..(p-1)//2);
- Fourier spectra of token embeddings, unembeddings and the neuron-logit map
  ``W_L = W_U @ W_out`` (shape (p, d_mlp));
- key frequency detection (default: top-k of the neuron-logit spectrum);
- restricted / excluded logits and losses in the 2D Fourier space of the
  (a, b) input grid, with the same diagonal-mode convention as C's causal
  Fourier ablation (modes (k, k) and (-k, -k));
- attention head and MLP neuron frequency structure analysis for circuit
  hypotheses.

This module does not import C's analysis/patching.py; C only consumes the JSON
files written by scripts/run_fourier.py.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

SOURCES = ("neuron_logit", "embedding", "unembedding", "combined")


# --------------------------------------------------------------------------- #
# Fourier basis on Z_p
# --------------------------------------------------------------------------- #

def fourier_frequencies(p: int) -> list[int]:
    """Positive frequencies 1..(p-1)//2 for odd p."""
    if p < 3 or p % 2 == 0:
        raise ValueError(f"p must be an odd integer >= 3, got {p}")
    return list(range(1, (p - 1) // 2 + 1))


def real_fourier_basis(p: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthonormal real Fourier basis over x = 0..p-1.

    Returns ``(frequencies, cos_basis, sin_basis)`` where the basis rows are
    ``sqrt(2/p) * cos(2*pi*k*x/p)`` and ``sqrt(2/p) * sin(2*pi*k*x/p)``,
    shape ``(F, p)`` with ``F = (p-1)//2``.
    """
    freqs = fourier_frequencies(p)
    k = torch.tensor(freqs, dtype=torch.float64, device=device)
    x = torch.arange(p, dtype=torch.float64, device=device)
    angles = 2.0 * math.pi * k[:, None] * x[None, :] / float(p)
    scale = math.sqrt(2.0 / float(p))
    frequencies = torch.tensor(freqs, dtype=torch.long, device=device)
    return frequencies, scale * torch.cos(angles), scale * torch.sin(angles)


def fourier_power_spectrum(matrix: torch.Tensor, p: int) -> dict[str, torch.Tensor]:
    """Power of ``matrix[:p]`` (p rows, any trailing dims) per frequency.

    For each frequency ``k`` the coefficient is the pair of inner products
    with the orthonormal cosine / sine basis vectors; ``power[k]`` is the sum
    of squared coefficients over all trailing dims and both phases.  With the
    orthonormal basis Parseval gives
    ``power.sum() + power_zero == total_power == ||M||_F^2``.
    """
    if matrix.shape[0] < p:
        raise ValueError(f"matrix must have at least p={p} rows, got {matrix.shape[0]}")
    m = matrix[:p].detach().to(dtype=torch.float64)
    flat = m.reshape(p, -1)
    frequencies, cos_basis, sin_basis = real_fourier_basis(p, device=m.device)
    cos_coeffs = cos_basis @ flat
    sin_coeffs = sin_basis @ flat
    power = (cos_coeffs**2 + sin_coeffs**2).sum(dim=1)
    mean_component = flat.mean(dim=0) * math.sqrt(float(p))
    power_zero = (mean_component**2).sum()
    total_power = (flat**2).sum()
    return {
        "frequencies": frequencies,
        "power": power,
        "power_zero": power_zero,
        "total_power": total_power,
    }


def _spectrum_to_lists(spectrum: dict[str, torch.Tensor]) -> dict[str, Any]:
    return {
        "frequencies": [int(k) for k in spectrum["frequencies"].tolist()],
        "power": [float(v) for v in spectrum["power"].tolist()],
        "power_zero": float(spectrum["power_zero"]),
        "total_power": float(spectrum["total_power"]),
    }


def gini(values: Iterable[float]) -> float:
    arr = np.sort(np.asarray(list(values), dtype=np.float64))
    if arr.size == 0 or arr.sum() <= 0:
        return 0.0
    n = arr.size
    cumulative = np.cumsum(arr)
    return float((n + 1 - 2.0 * np.sum(cumulative) / cumulative[-1]) / n)


# --------------------------------------------------------------------------- #
# Weight-level spectra
# --------------------------------------------------------------------------- #

def embedding_spectral_analysis(model: torch.nn.Module, p: int) -> dict[str, Any]:
    """Fourier spectra of token embedding, unembedding and their sum."""
    tok_emb = model.tok_emb.weight.detach().cpu()
    unembed = model.unembed.weight.detach().cpu()
    if tok_emb.shape[0] < p or unembed.shape[0] != p:
        raise ValueError("embedding / unembedding rows do not match p")
    emb_spec = _spectrum_to_lists(fourier_power_spectrum(tok_emb[:p], p))
    unemb_spec = _spectrum_to_lists(fourier_power_spectrum(unembed, p))
    combined_spec = _spectrum_to_lists(fourier_power_spectrum(tok_emb[:p] + unembed, p))
    return {
        "embedding": emb_spec,
        "unembedding": unemb_spec,
        "combined": combined_spec,
    }


def neuron_logit_map(model: torch.nn.Module) -> torch.Tensor:
    """``W_L = W_U @ W_out`` with shape (p, d_mlp) (contract section 1.1)."""
    unembed = model.unembed.weight.detach()
    mlp_out = model.mlp_out.weight.detach()
    return unembed @ mlp_out


def neuron_logit_spectrum(model: torch.nn.Module, p: int) -> dict[str, torch.Tensor]:
    return fourier_power_spectrum(neuron_logit_map(model).cpu(), p)


def frequency_scores(model: torch.nn.Module, p: int) -> dict[str, Any]:
    """Per-frequency power from all weight-level sources."""
    emb = embedding_spectral_analysis(model, p)
    wl = _spectrum_to_lists(neuron_logit_spectrum(model, p))
    return {
        "frequencies": wl["frequencies"],
        "embedding": emb["embedding"]["power"],
        "unembedding": emb["unembedding"]["power"],
        "combined": emb["combined"]["power"],
        "neuron_logit": wl["power"],
        "neuron_logit_power_zero": wl["power_zero"],
        "neuron_logit_total_power": wl["total_power"],
    }


def detect_key_frequencies(
    model: torch.nn.Module,
    p: int,
    top_k: int | None = None,
    source: str = "neuron_logit",
    threshold_ratio: float = 0.05,
    max_frequencies: int = 8,
) -> dict[str, Any]:
    """Pick key frequencies from one spectral source.

    Two selection modes:
    - ``top_k`` given: fixed top-k frequencies by score;
    - ``top_k=None``: keep every frequency whose score is at least
      ``threshold_ratio * max_score`` (capped at ``max_frequencies``), which
      separates the few dominant frequencies from the noise floor.

    Returns an ascending, de-duplicated list of key frequencies in
    ``1..(p-1)//2`` plus the full score table for reporting.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")
    if top_k is None and not 0 < threshold_ratio <= 1:
        raise ValueError("threshold_ratio must be in (0, 1]")
    if max_frequencies < 1:
        raise ValueError("max_frequencies must be >= 1")
    scores = frequency_scores(model, p)
    freqs = scores["frequencies"]
    source_scores = np.asarray(scores[source], dtype=np.float64)
    order = sorted(range(len(freqs)), key=lambda i: (-source_scores[i], freqs[i]))
    if top_k is not None:
        k = min(int(top_k), len(freqs))
        selected = order[:k]
        method = f"{source}_top{k}"
        threshold_ratio_value: float | None = None
    else:
        max_score = float(source_scores.max()) if len(source_scores) else 0.0
        cutoff = max_score * float(threshold_ratio)
        selected = [
            i for i in order if source_scores[i] >= cutoff
        ][: int(max_frequencies)]
        if not selected:
            selected = order[:1]
        method = f"{source}_threshold{threshold_ratio:g}"
        threshold_ratio_value = float(threshold_ratio)
    key_frequencies = sorted(int(freqs[i]) for i in selected)
    return {
        "key_frequencies": key_frequencies,
        "method": method,
        "source": source,
        "top_k": (int(top_k) if top_k is not None else None),
        "threshold_ratio": threshold_ratio_value,
        "max_frequencies": int(max_frequencies),
        "gini": gini(source_scores),
        "scores": scores,
    }


# --------------------------------------------------------------------------- #
# Fourier-space restricted / excluded logits and progress measures
# --------------------------------------------------------------------------- #

def build_key_mode_mask(p: int, key_frequencies: Iterable[int], mode: str) -> torch.Tensor:
    """Boolean mask over (a_freq, b_freq) modes for restricted / excluded logits.

    Keeps the diagonal modes (k, k) and (-k, -k) of the key frequencies; the
    zero mode (input mean) is always kept, matching C's causal Fourier mask.
    """
    key_mask = torch.zeros(p, p, dtype=torch.bool)
    for k in key_frequencies:
        k = int(k)
        if not 1 <= k < p:
            raise ValueError(f"frequency out of range: {k}")
        key_mask[k, k] = True
        key_mask[(p - k) % p, (p - k) % p] = True
    if mode == "restricted":
        mask = key_mask.clone()
        mask[0, 0] = True
        return mask
    if mode == "excluded":
        mask = ~key_mask
        mask[0, 0] = True
        return mask
    raise ValueError("mode must be 'restricted' or 'excluded'")


def apply_fourier_logit_mask(
    grid: torch.Tensor,
    p: int,
    key_frequencies: Iterable[int],
    mode: str,
) -> torch.Tensor:
    """Keep/remove key diagonal modes in the 2D (a, b) Fourier transform.

    ``grid`` is the full logits grid with shape (p, p, p) indexed [a, b, c] or
    flattened (p*p, p) in row-major (a outer, b inner) order.
    """
    original_shape = grid.shape
    if grid.dim() == 2:
        if grid.shape[0] != p * p:
            raise ValueError("flattened logits must have p*p rows")
        tensor = grid.reshape(p, p, grid.shape[1])
    elif grid.dim() == 3 and grid.shape[:2] == (p, p):
        tensor = grid
    else:
        raise ValueError("logits must be (p, p, c) or (p*p, p)")

    mask = build_key_mode_mask(p, key_frequencies, mode).to(tensor.device)
    mean = tensor.mean(dim=(0, 1), keepdim=True)
    spectrum = torch.fft.fft2(tensor - mean, dim=(0, 1))
    rebuilt = torch.fft.ifft2(spectrum * mask[:, :, None], dim=(0, 1)).real + mean
    return rebuilt.reshape(original_shape)


def build_all_pairs(p: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """All (a, b) pairs in contract row-major order (a outer, b inner)."""
    a = torch.arange(p, device=device).repeat_interleave(p)
    b = torch.arange(p, device=device).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    y = (a + b) % p
    return x, y


@torch.no_grad()
def all_pair_logits_grid(
    model: torch.nn.Module,
    p: int,
    device: str | torch.device = "cpu",
    batch_size: int = 4096,
) -> torch.Tensor:
    """Logits for all p^2 inputs at the "=" position, reshaped (p, p, p)."""
    was_training = model.training
    model.eval()
    x, _ = build_all_pairs(p, device=device)
    chunks: list[torch.Tensor] = []
    for start in range(0, p * p, batch_size):
        logits = model(x[start:start + batch_size])
        chunks.append(logits.detach().float().cpu())
    if was_training:
        model.train()
    grid = torch.cat(chunks, dim=0)
    if grid.shape[-1] != p:
        raise ValueError(f"model returned {grid.shape[-1]} logits, expected p={p}")
    return grid.reshape(p, p, p)


def _metrics_from_flat_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    loss = F.cross_entropy(logits, labels).item()
    accuracy = (logits.argmax(dim=-1) == labels).float().mean().item()
    return {"loss": float(loss), "accuracy": float(accuracy), "n": int(labels.numel())}


def evaluate_fourier_metrics(
    grid: torch.Tensor,
    p: int,
    train_idx: torch.Tensor | None = None,
    test_idx: torch.Tensor | None = None,
    key_frequencies: Sequence[int] = (),
) -> dict[str, Any]:
    """Total / restricted / excluded loss and accuracy on train and test splits."""
    grid = grid.float().cpu()
    all_x, all_y = build_all_pairs(p)
    labels = all_y.long()
    splits: dict[str, torch.Tensor | None] = {"train": train_idx, "test": test_idx}
    if train_idx is None and test_idx is None:
        splits = {"all": None}

    variants: dict[str, torch.Tensor] = {"total": grid}
    if len(key_frequencies) > 0:
        variants["restricted"] = apply_fourier_logit_mask(grid, p, key_frequencies, "restricted")
        variants["excluded"] = apply_fourier_logit_mask(grid, p, key_frequencies, "excluded")

    result: dict[str, Any] = {}
    for variant, logit_grid in variants.items():
        flat = logit_grid.reshape(p * p, p)
        per_split: dict[str, dict[str, float]] = {}
        for split_name, idx in splits.items():
            if idx is None:
                idx_t = torch.arange(p * p)
            else:
                idx_t = torch.as_tensor(idx, dtype=torch.long).cpu()
            per_split[split_name] = _metrics_from_flat_logits(flat[idx_t], labels[idx_t])
        result[variant] = per_split

    # Share of the logit variance (after removing the input mean) carried by
    # the key diagonal modes.  Full-grid quantity, independent of the split.
    if len(key_frequencies) > 0:
        raw64 = grid.double()
        centered = raw64 - raw64.mean(dim=(0, 1), keepdim=True)
        restricted64 = apply_fourier_logit_mask(raw64, p, key_frequencies, "restricted")
        restricted_centered = restricted64 - raw64.mean(dim=(0, 1), keepdim=True)
        denominator = float((centered**2).sum().item())
        numerator = float((restricted_centered**2).sum().item())
        result["key_mode_variance_fraction"] = numerator / denominator if denominator > 0 else 0.0
    else:
        result["key_mode_variance_fraction"] = 0.0
    result["n_key_frequencies"] = int(len(key_frequencies))
    return result


# --------------------------------------------------------------------------- #
# Head / neuron frequency structure
# --------------------------------------------------------------------------- #

def diagonal_frequency_power(
    grid: torch.Tensor,
    p: int,
) -> tuple[list[int], torch.Tensor, float]:
    """Power of diagonal Fourier modes (k, k) / (-k, -k) of a (p, p, c) grid.

    Returns ``(frequencies, power_per_frequency, total_off_mean_power)``.
    """
    tensor = grid.detach().to(dtype=torch.float64).cpu()
    if tensor.dim() != 3 or tensor.shape[:2] != (p, p):
        raise ValueError("grid must be (p, p, c)")
    centered = tensor - tensor.mean(dim=(0, 1), keepdim=True)
    spectrum = torch.fft.fft2(centered, dim=(0, 1))
    total = float((spectrum.abs() ** 2).sum().item())
    freqs = fourier_frequencies(p)
    powers = []
    for k in freqs:
        pos_power = (spectrum[k, k, :].abs() ** 2).sum()
        neg_power = (spectrum[(p - k) % p, (p - k) % p, :].abs() ** 2).sum()
        powers.append(float((pos_power + neg_power).item()))
    return freqs, torch.tensor(powers, dtype=torch.float64), total


def _diagonal_summary(
    grid: torch.Tensor,
    p: int,
    key_frequencies: Sequence[int],
    top_n: int = 3,
) -> dict[str, Any]:
    freqs, powers, total = diagonal_frequency_power(grid, p)
    power_list = [float(v) for v in powers.tolist()]
    key_set = {int(k) for k in key_frequencies}
    key_power = sum(power for k, power in zip(freqs, power_list) if k in key_set)
    order = sorted(range(len(freqs)), key=lambda i: (-power_list[i], freqs[i]))
    top = [{"frequency": int(freqs[i]), "power": float(power_list[i])} for i in order[:top_n]]
    return {
        "top_frequencies": top,
        "top_frequency": int(freqs[order[0]]) if order else None,
        "key_frequency_power": key_power,
        "key_frequency_fraction": key_power / total if total > 0 else 0.0,
        "diagonal_fraction": float(powers.sum().item()) / total if total > 0 else 0.0,
        "total_off_mean_power": total,
    }


@torch.no_grad()
def analyze_heads(
    model: torch.nn.Module,
    p: int,
    key_frequencies: Sequence[int],
    device: str | torch.device = "cpu",
    batch_size: int = 2048,
) -> list[dict[str, Any]]:
    """Mean attention patterns and key-frequency content of each head's logit contribution."""
    config = model.config
    n_heads = int(config.n_heads)
    d_model = int(config.d_model)
    head_dim = d_model // n_heads
    unembed = model.unembed.weight.detach().double().cpu()
    attn_out_weight = model.attn_out.weight.detach().double().cpu()  # (d_model, d_model)
    readouts = [
        unembed @ attn_out_weight[:, h * head_dim:(h + 1) * head_dim]  # (p, head_dim)
        for h in range(n_heads)
    ]

    was_training = model.training
    model.eval()
    x, _ = build_all_pairs(p, device=device)
    attn_sum = torch.zeros(n_heads, int(config.seq_len), int(config.seq_len), dtype=torch.float64)
    contributions: list[list[torch.Tensor]] = [[] for _ in range(n_heads)]
    for start in range(0, p * p, batch_size):
        _, cache = model(x[start:start + batch_size], return_cache=True)
        attn_sum += cache["attn_weights"].detach().double().cpu().sum(dim=0)
        head_outputs = cache["head_outputs"].detach().double().cpu()  # (B, T, H, d_head)
        for h in range(n_heads):
            head_out_last = head_outputs[:, -1, h, :]  # (B, head_dim)
            contrib = head_out_last @ readouts[h].T  # (B, p)
            contributions[h].append(contrib)
    if was_training:
        model.train()

    n_pairs = p * p
    results: list[dict[str, Any]] = []
    for h in range(n_heads):
        mean_attn = attn_sum[h] / float(n_pairs)
        contrib_grid = torch.cat(contributions[h], dim=0).reshape(p, p, p)
        rms = float(contrib_grid.pow(2).mean().sqrt().item())
        summary = _diagonal_summary(contrib_grid, p, key_frequencies)
        results.append(
            {
                "head": h,
                "mean_attention": [[float(v) for v in row] for row in mean_attn.tolist()],
                "attn_query_last": [float(v) for v in mean_attn[-1].tolist()],
                "logit_contribution_rms": rms,
                "key_frequency_rms": rms * math.sqrt(max(summary["key_frequency_fraction"], 0.0)),
                **summary,
            }
        )
    return results


@torch.no_grad()
def analyze_neurons(
    model: torch.nn.Module,
    p: int,
    key_frequencies: Sequence[int],
    device: str | torch.device = "cpu",
    batch_size: int = 2048,
) -> dict[str, Any]:
    """Per-neuron neuron-logit frequency, activation frequency and activation stats."""
    w_l = neuron_logit_map(model).detach().double().cpu()  # (p, d_mlp)
    d_mlp = int(w_l.shape[1])
    frequencies, cos_basis, sin_basis = real_fourier_basis(p)
    cos_coeffs = cos_basis @ w_l  # (F, d_mlp)
    sin_coeffs = sin_basis @ w_l
    wl_power = cos_coeffs**2 + sin_coeffs**2  # (F, d_mlp)
    wl_max_power, wl_argmax = wl_power.max(dim=0)
    wl_total = (w_l**2).sum(dim=0).clamp_min(1e-12)
    wl_frequency = frequencies[wl_argmax]
    wl_amplitude = wl_max_power.sqrt()
    wl_concentration = wl_max_power / wl_total

    was_training = model.training
    model.eval()
    x, _ = build_all_pairs(p, device=device)
    activation_chunks: list[torch.Tensor] = []
    for start in range(0, p * p, batch_size):
        _, cache = model(x[start:start + batch_size], return_cache=True)
        activation_chunks.append(cache["mlp_act"][:, -1, :].detach().float().cpu())
    if was_training:
        model.train()
    activations = torch.cat(activation_chunks, dim=0).reshape(p, p, d_mlp)  # (a, b, neuron)
    mean_activation = activations.mean(dim=(0, 1))
    active_fraction = (activations > 0).float().mean(dim=(0, 1))
    max_activation = activations.amax(dim=(0, 1))

    centered = activations - activations.mean(dim=(0, 1), keepdim=True)
    spectrum = torch.fft.fft2(centered, dim=(0, 1))  # (p, p, d_mlp) complex64
    pos = frequencies
    neg = (p - frequencies) % p
    act_diag_power = (spectrum[pos, pos, :].abs() ** 2 + spectrum[neg, neg, :].abs() ** 2)  # (F, d_mlp)
    act_max_power, act_argmax = act_diag_power.max(dim=0)
    act_total_diag = act_diag_power.sum(dim=0).clamp_min(1e-12)
    act_total = (spectrum.abs() ** 2).sum(dim=(0, 1)).clamp_min(1e-12)
    act_frequency = frequencies[act_argmax]
    act_concentration = act_max_power / act_total_diag
    act_diagonal_fraction = act_total_diag / act_total

    neurons = []
    for n in range(d_mlp):
        neurons.append(
            {
                "index": n,
                "wl_frequency": int(wl_frequency[n]),
                "wl_amplitude": float(wl_amplitude[n]),
                "wl_concentration": float(wl_concentration[n]),
                "act_frequency": int(act_frequency[n]),
                "act_concentration": float(act_concentration[n].item()),
                "act_diagonal_fraction": float(act_diagonal_fraction[n].item()),
                "mean_activation": float(mean_activation[n]),
                "active_fraction": float(active_fraction[n]),
                "max_activation": float(max_activation[n]),
            }
        )

    key_set = {int(k) for k in key_frequencies}
    max_wl_amplitude = float(wl_amplitude.max().item()) if d_mlp else 0.0
    amplitude_cutoff = 0.1 * max_wl_amplitude
    significant = wl_amplitude >= amplitude_cutoff if amplitude_cutoff > 0 else torch.zeros_like(wl_amplitude, dtype=torch.bool)
    key_frequency_counts = {
        int(k): int((wl_frequency == k).sum().item()) for k in sorted(key_set)
    }
    act_key_frequency_counts = {
        int(k): int((act_frequency == k).sum().item()) for k in sorted(key_set)
    }
    n_key_neurons = int(sum(1 for n in neurons if n["wl_frequency"] in key_set))
    return {
        "n_neurons": d_mlp,
        "neurons": neurons,
        "max_wl_amplitude": max_wl_amplitude,
        "amplitude_significance_cutoff": amplitude_cutoff,
        "n_neurons_significant_amplitude": int(significant.sum().item()),
        "n_neurons_significant_amplitude_in_key_frequencies": int(
            sum(1 for n, sig in zip(neurons, significant.tolist()) if sig and n["wl_frequency"] in key_set)
        ),
        "key_frequency_neuron_counts": key_frequency_counts,
        "activation_key_frequency_neuron_counts": act_key_frequency_counts,
        "n_neurons_wl_in_key_frequencies": n_key_neurons,
        "n_neurons_act_in_key_frequencies": int(
            sum(1 for n in neurons if n["act_frequency"] in key_set)
        ),
        "activation_frequency_agreement": float(
            (wl_frequency == act_frequency).double().mean().item()
        ),
    }


def select_neuron_candidates(
    neuron_analysis: Mapping[str, Any] | dict[str, Any],
    key_frequencies: Sequence[int],
    top_n: int = 12,
) -> list[dict[str, Any]]:
    key_set = {int(k) for k in key_frequencies}
    candidates = [
        neuron
        for neuron in neuron_analysis["neurons"]
        if neuron["wl_frequency"] in key_set
    ]
    candidates.sort(
        key=lambda n: (
            -(n["wl_amplitude"] * max(n["wl_concentration"], 0.0)),
            n["index"],
        )
    )
    selected = []
    for neuron in candidates[:top_n]:
        evidence = (
            f"neuron-logit Fourier freq={neuron['wl_frequency']} "
            f"(amplitude={neuron['wl_amplitude']:.3f}, concentration={neuron['wl_concentration']:.2f}); "
            f"activation Fourier freq={neuron['act_frequency']} "
            f"(concentration={neuron['act_concentration']:.2f}, active_fraction={neuron['active_fraction']:.2f})"
        )
        selected.append(
            {
                "index": int(neuron["index"]),
                "frequency": int(neuron["wl_frequency"]),
                "activation_frequency": int(neuron["act_frequency"]),
                "wl_amplitude": float(neuron["wl_amplitude"]),
                "wl_concentration": float(neuron["wl_concentration"]),
                "active_fraction": float(neuron["active_fraction"]),
                "evidence": evidence,
            }
        )
    return selected


def select_head_candidates(
    head_analysis: Sequence[Mapping[str, Any]],
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    ordered = sorted(
        head_analysis,
        key=lambda h: (
            -float(h.get("key_frequency_rms", 0.0)),
            -float(h["key_frequency_fraction"]),
            -float(h["logit_contribution_rms"]),
            int(h["head"]),
        ),
    )
    if top_n is not None:
        ordered = ordered[:top_n]
    candidates = []
    for rank, head in enumerate(ordered, start=1):
        top_freqs = ", ".join(
            f"{entry['frequency']}" for entry in head.get("top_frequencies", [])[:3]
        )
        evidence = (
            f"rank {rank}: key-frequency share of attention logit contribution="
            f"{head['key_frequency_fraction']:.3f} (diagonal share={head['diagonal_fraction']:.3f}); "
            f"key-mode contribution RMS={head.get('key_frequency_rms', 0.0):.4f}; "
            f"contribution RMS={head['logit_contribution_rms']:.3f}; "
            f"top diagonal frequencies=[{top_freqs}]; "
            f"mean attn from '=' to (a,b,=)="
            f"{['%.2f' % v for v in head['attn_query_last']]}"
        )
        candidates.append(
            {
                "layer": 0,
                "head": int(head["head"]),
                "rank": rank,
                "key_frequency_fraction": float(head["key_frequency_fraction"]),
                "diagonal_fraction": float(head["diagonal_fraction"]),
                "key_frequency_rms": float(head.get("key_frequency_rms", 0.0)),
                "logit_contribution_rms": float(head["logit_contribution_rms"]),
                "evidence": evidence,
            }
        )
    return candidates

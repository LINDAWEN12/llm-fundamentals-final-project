"""Induction-head probes for causal language models.

The protocol follows the contract in docs/接口契约.md:
- random token IDs in the first half, repeated in the second half;
- induction score = attention from the second occurrence to the token that followed
  the first occurrence;
- induction loss = next-token CE on second-half positions;
- head ablation zeroes the head slice before the attention output projection.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel


def load_model(
    model_name: str,
    device: str | torch.device = "cpu",
    revision: str | None = None,
) -> torch.nn.Module:
    device = torch.device(device)
    if model_name in {"tiny-gpt2", "tiny_gpt2"}:
        torch.manual_seed(0)
        config = GPT2Config(
            vocab_size=256,
            n_positions=64,
            n_ctx=64,
            n_embd=32,
            n_layer=2,
            n_head=2,
            bos_token_id=0,
            eos_token_id=0,
            attn_implementation="eager",
        )
        model = GPT2LMHeadModel(config)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
    model.to(device)
    model.eval()
    return model


def get_vocab_size(model: torch.nn.Module) -> int:
    return int(model.get_input_embeddings().weight.shape[0])


def arch_info(model: torch.nn.Module) -> tuple[int, int, int, int]:
    """Return (num_layers, num_heads, hidden_size, head_dim)."""
    config = model.config
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
        num_heads = int(getattr(config, "n_head", getattr(config, "num_attention_heads")))
        hidden = int(getattr(config, "n_embd", getattr(config, "hidden_size")))
    elif hasattr(model, "gpt_neox"):
        layers = model.gpt_neox.layers
        num_heads = int(config.num_attention_heads)
        hidden = int(config.hidden_size)
    else:
        raise TypeError(f"Unsupported model architecture: {type(model).__name__}")
    head_dim = hidden // num_heads
    return len(layers), num_heads, hidden, head_dim


def get_output_projection(model: torch.nn.Module, layer_idx: int) -> torch.nn.Module:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx].attn.c_proj
    if hasattr(model, "gpt_neox"):
        return model.gpt_neox.layers[layer_idx].attention.dense
    raise TypeError(f"Unsupported model architecture: {type(model).__name__}")


def make_repeated_ids(
    vocab_size: int,
    num_sequences: int,
    half_length: int,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    if half_length <= 0:
        raise ValueError("half_length must be positive")
    if vocab_size < half_length:
        raise ValueError("vocab_size must be >= half_length to sample unique tokens")
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(num_sequences):
        first = torch.randperm(vocab_size, generator=generator)[:half_length]
        rows.append(torch.cat([first, first]))
    return torch.stack(rows, dim=0).to(device)


def valid_sequence_length(model: torch.nn.Module, seq_len: int) -> bool:
    config = model.config
    max_positions = getattr(config, "n_positions", getattr(config, "max_position_embeddings", None))
    if max_positions is None:
        return True
    return seq_len <= int(max_positions)


@torch.no_grad()
def forward_with_attentions(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    outputs = model(input_ids=input_ids, output_attentions=True, use_cache=False)
    if outputs.attentions is None:
        raise RuntimeError("Model did not return attention weights")
    return outputs.logits, tuple(outputs.attentions)


def induction_scores(attentions: Sequence[torch.Tensor], half_length: int) -> torch.Tensor:
    """Mean induction attention per layer/head; shape (num_layers, num_heads)."""
    scores = []
    for attn in attentions:  # (B, H, T, T)
        if attn.shape[-1] < 2 * half_length:
            raise ValueError("sequence shorter than 2 * half_length")
        sub = attn[:, :, half_length : 2 * half_length - 1, 1:half_length]
        diag = sub.diagonal(dim1=-2, dim2=-1)  # (B, H, half_length-1)
        scores.append(diag.mean(dim=(0, 2)))
    return torch.stack(scores, dim=0)  # (layers, heads)


def previous_token_scores(attentions: Sequence[torch.Tensor]) -> torch.Tensor:
    scores = []
    for attn in attentions:
        # query t attends to key t-1, for t >= 1
        diag = attn[:, :, 1:, :-1].diagonal(dim1=-2, dim2=-1)
        scores.append(diag.mean(dim=(0, 2)))
    return torch.stack(scores, dim=0)


def induction_loss(logits: torch.Tensor, input_ids: torch.Tensor, half_length: int) -> torch.Tensor:
    if half_length < 2:
        raise ValueError("half_length must be at least 2")
    if input_ids.shape[1] < 2 * half_length:
        raise ValueError("sequence shorter than 2 * half_length")
    selected_logits = logits[:, half_length : 2 * half_length - 1, :]
    labels = input_ids[:, half_length + 1 : 2 * half_length]
    return F.cross_entropy(
        selected_logits.reshape(-1, selected_logits.size(-1)),
        labels.reshape(-1),
    )


def head_ablation_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    layer: int,
    head: int,
    half_length: int,
) -> float:
    num_layers, num_heads, _, head_dim = arch_info(model)
    if not 0 <= layer < num_layers:
        raise ValueError(f"layer out of range: {layer}")
    if not 0 <= head < num_heads:
        raise ValueError(f"head out of range: {head}")

    projection = get_output_projection(model, layer)
    start, end = head * head_dim, (head + 1) * head_dim

    def pre_hook(_module, args):
        hidden_states = args[0]
        modified = hidden_states.clone()
        modified[..., start:end] = 0
        return (modified,) + tuple(args[1:])

    handle = projection.register_forward_pre_hook(pre_hook)
    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=False)
            loss = induction_loss(outputs.logits, input_ids, half_length)
        return float(loss.item())
    finally:
        handle.remove()


def _head_list(scores: torch.Tensor, top_k: int) -> list[dict[str, Any]]:
    flat = scores.detach().float().cpu().reshape(-1)
    k = min(top_k, flat.numel())
    values, indices = torch.topk(flat, k=k, largest=True, sorted=True)
    num_heads = scores.shape[1]
    return [
        {
            "layer": int(idx.item() // num_heads),
            "head": int(idx.item() % num_heads),
            "score": float(value.item()),
        }
        for value, idx in zip(values, indices)
    ]


def analyze_induction(
    model: torch.nn.Module,
    num_sequences: int = 32,
    half_length: int = 32,
    seed: int = 0,
    top_k: int = 5,
    random_heads: int = 3,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    vocab_size = get_vocab_size(model)
    seq_len = 2 * half_length
    if not valid_sequence_length(model, seq_len):
        raise ValueError(f"sequence length {seq_len} exceeds model max positions")

    input_ids = make_repeated_ids(
        vocab_size=vocab_size,
        num_sequences=num_sequences,
        half_length=half_length,
        seed=seed,
        device=device,
    )
    logits, attentions = forward_with_attentions(model, input_ids)
    scores = induction_scores(attentions, half_length)
    prev_scores = previous_token_scores(attentions)
    baseline_loss = float(induction_loss(logits, input_ids, half_length).item())
    top_heads = _head_list(scores, top_k)
    num_layers, num_heads, hidden, _ = arch_info(model)

    top_set = {(item["layer"], item["head"]) for item in top_heads}
    remaining = [
        (layer, head)
        for layer in range(num_layers)
        for head in range(num_heads)
        if (layer, head) not in top_set
    ]
    generator = torch.Generator().manual_seed(seed + 1)
    random_choices: list[tuple[int, int]] = []
    if random_heads > 0 and remaining:
        order = torch.randperm(len(remaining), generator=generator)[: min(random_heads, len(remaining))]
        random_choices = [remaining[int(i)] for i in order.tolist()]

    ablations: list[dict[str, Any]] = []
    for item in top_heads:
        ablated = head_ablation_loss(model, input_ids, item["layer"], item["head"], half_length)
        ablations.append(
            {
                "layer": item["layer"],
                "head": item["head"],
                "is_random_control": False,
                "baseline_loss": baseline_loss,
                "ablated_loss": ablated,
                "loss_increase": ablated - baseline_loss,
                "induction_score": item["score"],
            }
        )
    for layer, head in random_choices:
        ablated = head_ablation_loss(model, input_ids, layer, head, half_length)
        ablations.append(
            {
                "layer": layer,
                "head": head,
                "is_random_control": True,
                "baseline_loss": baseline_loss,
                "ablated_loss": ablated,
                "loss_increase": ablated - baseline_loss,
                "induction_score": float(scores[layer, head].item()),
            }
        )

    return {
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "hidden_size": hidden,
        "num_sequences": num_sequences,
        "half_length": half_length,
        "seed": seed,
        "baseline_induction_loss": baseline_loss,
        "induction_scores": scores.detach().cpu().tolist(),
        "previous_token_scores": prev_scores.detach().cpu().tolist(),
        "top_heads": top_heads,
        "ablations": ablations,
    }

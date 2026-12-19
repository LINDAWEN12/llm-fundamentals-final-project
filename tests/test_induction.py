from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from analysis.induction import (
    analyze_induction,
    arch_info,
    forward_with_attentions,
    get_output_projection,
    get_vocab_size,
    head_ablation_loss,
    induction_loss,
    induction_scores,
    load_model,
    make_repeated_ids,
    previous_token_scores,
)


@pytest.fixture()
def tiny_model():
    return load_model("tiny-gpt2", device="cpu")


def test_tiny_model_arch(tiny_model):
    num_layers, num_heads, hidden, head_dim = arch_info(tiny_model)
    assert (num_layers, num_heads, hidden, head_dim) == (2, 2, 32, 16)
    assert get_vocab_size(tiny_model) == 256
    assert get_output_projection(tiny_model, 0) is not None


def test_make_repeated_ids():
    ids = make_repeated_ids(vocab_size=256, num_sequences=3, half_length=8, seed=0)
    assert ids.shape == (3, 16)
    assert torch.equal(ids[:, :8], ids[:, 8:])
    for row in ids:
        assert len(torch.unique(row[:8])) == 8
    with pytest.raises(ValueError):
        make_repeated_ids(vocab_size=10, num_sequences=1, half_length=11)


def test_forward_attentions_and_scores(tiny_model):
    ids = make_repeated_ids(vocab_size=256, num_sequences=2, half_length=8, seed=0)
    logits, attentions = forward_with_attentions(tiny_model, ids)
    assert logits.shape == (2, 16, 256)
    assert len(attentions) == 2
    assert attentions[0].shape == (2, 2, 16, 16)
    scores = induction_scores(attentions, half_length=8)
    assert scores.shape == (2, 2)
    assert torch.isfinite(scores).all()
    assert (scores >= 0).all() and (scores <= 1).all()
    prev = previous_token_scores(attentions)
    assert prev.shape == (2, 2)
    assert torch.isfinite(prev).all()


def test_induction_loss_matches_manual(tiny_model):
    ids = make_repeated_ids(vocab_size=256, num_sequences=2, half_length=4, seed=0)
    logits, _ = forward_with_attentions(tiny_model, ids)
    loss = induction_loss(logits, ids, half_length=4)
    manual = F.cross_entropy(
        logits[:, 4:7, :].reshape(-1, 256),
        ids[:, 5:8].reshape(-1),
    )
    assert torch.allclose(loss, manual)
    assert math.isfinite(float(loss.item()))


def test_head_ablation_finite_and_hook_removed(tiny_model):
    ids = make_repeated_ids(vocab_size=256, num_sequences=2, half_length=4, seed=0)
    before = head_ablation_loss(tiny_model, ids, layer=0, head=0, half_length=4)
    after = head_ablation_loss(tiny_model, ids, layer=1, head=1, half_length=4)
    assert math.isfinite(before) and math.isfinite(after)
    projection = get_output_projection(tiny_model, 0)
    assert len(projection._forward_pre_hooks) == 0
    with pytest.raises(ValueError):
        head_ablation_loss(tiny_model, ids, layer=99, head=0, half_length=4)


def test_analyze_induction_tiny(tiny_model):
    result = analyze_induction(
        tiny_model,
        num_sequences=4,
        half_length=4,
        seed=0,
        top_k=2,
        random_heads=1,
        device="cpu",
    )
    assert result["vocab_size"] == 256
    assert result["num_layers"] == 2 and result["num_heads"] == 2
    assert len(result["induction_scores"]) == 2
    assert len(result["induction_scores"][0]) == 2
    assert len(result["top_heads"]) == 2
    assert len(result["ablations"]) == 3
    assert sum(row["is_random_control"] for row in result["ablations"]) == 1
    assert math.isfinite(result["baseline_induction_loss"])
    for row in result["ablations"]:
        assert math.isfinite(row["ablated_loss"])

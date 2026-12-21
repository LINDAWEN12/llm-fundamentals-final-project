from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from analysis.patching import (
    SITE_COMPONENTS,
    ablation_interventions,
    ablation_rows,
    activation_patching_metrics,
    activation_patching_table,
    apply_fourier_mask,
    build_all_pairs,
    component_ablation_table,
    evaluate,
    fourier_ablation_metrics,
    head_ablation_table,
    load_split_indices,
    make_corrupt_pairs,
    neuron_ablation_table,
    positions_to_indices,
    _replace_positions,
    split_tensors,
)
from tests.contract_mock import ModAddConfig, ModAddTransformer


@pytest.fixture()
def model() -> ModAddTransformer:
    torch.manual_seed(0)
    return ModAddTransformer(ModAddConfig(p=7, d_model=16, n_heads=2, d_mlp=32))


@pytest.fixture()
def all_pairs() -> tuple[torch.Tensor, torch.Tensor]:
    return build_all_pairs(7)


def test_forward_cache_shapes(model: ModAddTransformer, all_pairs):
    x, y = all_pairs
    logits, cache = model(x, return_cache=True)
    assert logits.shape == (49, 7)
    assert cache["head_outputs"].shape == (49, 3, 2, 8)
    assert cache["attn_weights"].shape == (49, 2, 3, 3)
    assert cache["mlp_act"].shape == (49, 3, 32)
    assert cache["h_final"].shape == (49, 3, 16)
    assert cache["logits"].shape == (49, 3, 7)
    assert torch.allclose(cache["logits"][:, -1, :], logits)


def test_positions_to_indices():
    assert positions_to_indices("last") == [2]
    assert positions_to_indices("all") == [0, 1, 2]
    assert positions_to_indices("0,2") == [0, 2]
    with pytest.raises(ValueError):
        positions_to_indices("3")


def test_clean_to_clean_patching_is_identity(model: ModAddTransformer, all_pairs):
    x, y = all_pairs
    for component in ("attn_out", "mlp_act", "h_final", "h0"):
        result = activation_patching_metrics(
            model, x, y, x, component=component, positions="all"
        )
        assert result["clean"]["loss"] == pytest.approx(result["patched"]["loss"], abs=1e-6)
        assert result["clean"]["accuracy"] == pytest.approx(result["patched"]["accuracy"], abs=1e-6)
        assert abs(result["effect_loss"]) < 1e-7


def test_attn_out_last_position_restores_clean_logits(model: ModAddTransformer, all_pairs):
    x, y = all_pairs
    clean_x, clean_y = x[:32], y[:32]
    corrupt_x, _ = make_corrupt_pairs(clean_x, clean_y, 7)
    assert not torch.equal(clean_x, corrupt_x)
    clean_logits, cache = model(clean_x, return_cache=True)
    patched = model(
        corrupt_x,
        interventions={"attn_out": _replace_positions(cache["attn_out"], [2])},
    )
    assert torch.allclose(patched, clean_logits, atol=1e-6)


def test_h0_all_positions_restores_clean_logits(model: ModAddTransformer, all_pairs):
    x, y = all_pairs
    clean_x, clean_y = x[:32], y[:32]
    corrupt_x, _ = make_corrupt_pairs(clean_x, clean_y, 7)
    clean_logits, cache = model(clean_x, return_cache=True)
    patched = model(
        corrupt_x,
        interventions={"h0": _replace_positions(cache["h0"], [0, 1, 2])},
    )
    assert torch.allclose(patched, clean_logits, atol=1e-6)


def test_head_and_neuron_ablation_zero_the_right_site(model: ModAddTransformer, all_pairs):
    x, _ = all_pairs
    logits, cache = model(
        x, return_cache=True, interventions=ablation_interventions("head", 0)
    )
    assert torch.count_nonzero(cache["head_outputs"][:, :, 0, :]) == 0
    assert torch.count_nonzero(logits) > 0

    _, cache = model(
        x, return_cache=True, interventions=ablation_interventions("mlp_neuron", 3)
    )
    assert torch.count_nonzero(cache["mlp_act"][..., 3]) == 0


def test_ablation_tables(model: ModAddTransformer, all_pairs):
    x, y = all_pairs
    baseline = evaluate(model, x, y)
    head_rows = head_ablation_table(model, x, y, baseline=baseline)
    assert len(head_rows) == 2 * model.config.n_heads
    assert {row["metric"] for row in head_rows} == {"loss", "accuracy"}
    assert {row["component"] for row in head_rows} == {"head"}

    neuron_rows = neuron_ablation_table(model, x, y, neuron_indices=[0, 1], baseline=baseline)
    assert len(neuron_rows) == 4
    assert {row["index"] for row in neuron_rows} == {"0", "1"}

    component_rows = component_ablation_table(model, x, y, baseline=baseline)
    assert {row["component"] for row in component_rows} == {"attention", "mlp"}


def test_patching_table_shapes(model: ModAddTransformer, all_pairs):
    x, y = all_pairs
    clean_x, clean_y = x[:16], y[:16]
    corrupt_x, _ = make_corrupt_pairs(clean_x, clean_y, 7)
    rows = activation_patching_table(
        model,
        clean_x,
        clean_y,
        corrupt_x,
        components=("attn_out", "mlp_act"),
        positions=("last",),
        include_heads=True,
    )
    assert len(rows) == 2 + model.config.n_heads
    required = {
        "component", "index", "positions", "clean_loss", "corrupt_loss",
        "patched_loss", "clean_acc", "corrupt_acc", "patched_acc", "effect",
    }
    assert required.issubset(rows[0])
    assert all(math.isfinite(row["effect"]) for row in rows)


def test_fourier_mask_reconstruction():
    p = 5
    torch.manual_seed(0)
    grid = torch.randn(p, p, p)
    mean = grid.mean(dim=(0, 1), keepdim=True)
    restricted = apply_fourier_mask(grid, p, [1, 2], "restricted")
    excluded = apply_fourier_mask(grid, p, [1, 2], "excluded")
    assert torch.allclose(restricted + excluded - mean, grid, atol=1e-5)


def test_fourier_mask_restricted_recovers_sum_frequency():
    p = 7
    k = 2
    a = torch.arange(p).float().view(p, 1, 1)
    b = torch.arange(p).float().view(1, p, 1)
    c = torch.arange(p).float().view(1, 1, p)
    grid = torch.cos(2 * math.pi * k * (a + b - c) / p)
    rebuilt = apply_fourier_mask(grid, p, [k], "restricted")
    assert torch.allclose(rebuilt, grid, atol=1e-5)


def test_fourier_ablation_metrics(model: ModAddTransformer):
    result = fourier_ablation_metrics(model, 7, [1, 2])
    assert set(result) == {"baseline", "restricted", "excluded"}
    for metrics in result.values():
        assert math.isfinite(metrics["loss"])
        assert 0.0 <= metrics["accuracy"] <= 1.0


def test_split_tensors_and_ablation_rows(model: ModAddTransformer):
    x, y = build_all_pairs(7)
    train_idx = torch.arange(10)
    test_idx = torch.arange(10, 49)
    split = split_tensors(7, train_idx, test_idx)
    assert split["train_x"].shape == (10, 3)
    assert split["test_x"].shape == (39, 3)
    result = ablation_rows(
        {
            "component": "head",
            "index": "0",
            "baseline": {"loss": 1.0, "accuracy": 0.5},
            "ablated": {"loss": 2.0, "accuracy": 0.25},
            "delta_loss": 1.0,
            "delta_accuracy": -0.25,
        }
    )
    assert len(result) == 2
    assert result[0]["metric"] == "loss"
    assert result[0]["delta"] == pytest.approx(1.0)


_REPO = Path(__file__).resolve().parents[1]
_REAL_CKPT = _REPO / "checkpoints" / "modadd_p113_seed0" / "step_040000.pt"
_REAL_SPLIT = _REPO / "results" / "modadd_p113_seed0" / "split.npz"


@pytest.mark.skipif(
    not (_REAL_CKPT.exists() and _REAL_SPLIT.exists()),
    reason="real A checkpoint/split not available; use tests/contract_mock.py for unit tests",
)
def test_real_checkpoint_patching_recovers_clean_accuracy():
    from src.model import load_model_from_checkpoint

    model, _ = load_model_from_checkpoint(_REAL_CKPT, device="cpu")
    train_idx, test_idx = load_split_indices(str(_REAL_SPLIT))
    data = split_tensors(113, train_idx, test_idx)
    clean_x, clean_y = data["test_x"][:32], data["test_y"][:32]
    corrupt_x, _ = make_corrupt_pairs(clean_x, clean_y, 113)
    result = activation_patching_metrics(
        model, clean_x, clean_y, corrupt_x, component="attn_out", positions="last"
    )
    assert result["clean"]["accuracy"] > 0.9
    assert result["corrupt"]["accuracy"] < 0.5
    assert result["patched"]["accuracy"] > 0.9
    assert result["effect_accuracy"] > 0.5
    assert result["effect_loss"] > 0.0

from __future__ import annotations

import pytest
import torch

from src.data import build_all_pairs
from src.model import ModAddConfig, ModAddTransformer, load_model_from_checkpoint
from src.train import save_checkpoint

EXPECTED_STATE_KEYS = {
    "tok_emb.weight",
    "pos_emb.weight",
    "qkv.weight",
    "attn_out.weight",
    "mlp_in.weight",
    "mlp_out.weight",
    "unembed.weight",
}

CACHE_KEYS = {
    "h0",
    "attn_weights",
    "head_outputs",
    "attn_out",
    "h_attn",
    "mlp_pre",
    "mlp_act",
    "mlp_out",
    "h_final",
    "logits",
}


@pytest.fixture()
def small_config() -> ModAddConfig:
    return ModAddConfig(p=7, d_model=16, n_heads=2, d_mlp=32)


@pytest.fixture()
def model(small_config: ModAddConfig) -> ModAddTransformer:
    torch.manual_seed(0)
    return ModAddTransformer(small_config)


def test_config_validation():
    with pytest.raises(ValueError):
        ModAddConfig(p=1)
    with pytest.raises(ValueError):
        ModAddConfig(d_model=10, n_heads=3)
    with pytest.raises(ValueError):
        ModAddConfig(seq_len=4)


def test_default_config_param_count():
    model = ModAddTransformer(ModAddConfig())
    assert sum(param.numel() for param in model.parameters()) == 226048


def test_state_dict_keys_and_shapes(model: ModAddTransformer):
    state = model.state_dict()
    assert set(state) == EXPECTED_STATE_KEYS
    assert state["tok_emb.weight"].shape == (8, 16)
    assert state["pos_emb.weight"].shape == (3, 16)
    assert state["qkv.weight"].shape == (48, 16)
    assert state["attn_out.weight"].shape == (16, 16)
    assert state["mlp_in.weight"].shape == (32, 16)
    assert state["mlp_out.weight"].shape == (16, 32)
    assert state["unembed.weight"].shape == (7, 16)
    # Contract: all Linear layers have bias=False, no LayerNorm, no weight tying.
    for name, param in model.named_parameters():
        assert name in EXPECTED_STATE_KEYS
    assert model.tok_emb.weight.data_ptr() != model.unembed.weight.data_ptr()
    assert not any("norm" in name.lower() for name in state)


def test_forward_and_cache_shapes(model: ModAddTransformer):
    x, y = build_all_pairs(7)
    logits, cache = model(x, return_cache=True)
    assert logits.shape == (49, 7)
    assert set(cache) == CACHE_KEYS
    assert cache["h0"].shape == (49, 3, 16)
    assert cache["attn_weights"].shape == (49, 2, 3, 3)
    assert cache["head_outputs"].shape == (49, 3, 2, 8)
    assert cache["attn_out"].shape == (49, 3, 16)
    assert cache["h_attn"].shape == (49, 3, 16)
    assert cache["mlp_pre"].shape == (49, 3, 32)
    assert cache["mlp_act"].shape == (49, 3, 32)
    assert cache["mlp_out"].shape == (49, 3, 16)
    assert cache["h_final"].shape == (49, 3, 16)
    assert cache["logits"].shape == (49, 3, 7)
    assert torch.allclose(cache["logits"][:, 2, :], logits)
    assert torch.equal(model(x), logits)  # eval mode is deterministic


def test_causal_mask_and_attention_rows(model: ModAddTransformer):
    x, _ = build_all_pairs(7)
    _, cache = model(x[:16], return_cache=True)
    attn = cache["attn_weights"]
    # Upper triangle is masked: position 0 only sees 0, position 1 sees 0..1.
    assert torch.allclose(attn[:, :, 0, 1:], torch.zeros_like(attn[:, :, 0, 1:]))
    assert torch.allclose(attn[:, :, 1, 2], torch.zeros_like(attn[:, :, 1, 2]))
    assert torch.allclose(attn.sum(dim=-1), torch.ones_like(attn.sum(dim=-1)), atol=1e-6)
    assert torch.all(attn >= 0)


def test_residual_structure(model: ModAddTransformer):
    x, _ = build_all_pairs(7)
    _, cache = model(x[:8], return_cache=True)
    assert torch.allclose(cache["h_attn"], cache["h0"] + cache["attn_out"], atol=1e-6)
    assert torch.allclose(cache["h_final"], cache["h_attn"] + cache["mlp_out"], atol=1e-6)
    assert torch.allclose(cache["mlp_act"], torch.relu(cache["mlp_pre"]), atol=1e-6)
    z = cache["head_outputs"].reshape(8, 3, 16)
    assert torch.allclose(cache["attn_out"], model.attn_out(z), atol=1e-6)


@pytest.mark.parametrize(
    "site, expected_slice",
    [
        ("h0", (slice(None), slice(None), 0)),
        ("attn_out", (slice(None), slice(None), 0)),
        ("h_attn", (slice(None), slice(None), 0)),
        ("mlp_act", (slice(None), slice(None), 0)),
        ("mlp_out", (slice(None), slice(None), 0)),
        ("h_final", (slice(None), slice(None), 0)),
        ("logits", (slice(None), slice(None), 0)),
    ],
)
def test_intervention_applies_and_is_cached(model: ModAddTransformer, site, expected_slice):
    x, _ = build_all_pairs(7)
    base_logits, _ = model(x[:8], return_cache=True)
    calls = []

    def zero_first_channel(t: torch.Tensor) -> torch.Tensor:
        calls.append(t.clone())
        out = t.clone()
        out[expected_slice] = 0
        return out

    logits, cache = model(x[:8], return_cache=True, interventions={site: zero_first_channel})
    assert len(calls) == 1
    assert torch.count_nonzero(cache[site][expected_slice]) == 0
    assert not torch.allclose(logits, base_logits)


def test_head_and_neuron_interventions(model: ModAddTransformer):
    x, _ = build_all_pairs(7)

    def zero_head0(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        out[:, :, 0, :] = 0
        return out

    _, cache = model(x[:8], return_cache=True, interventions={"head_outputs": zero_head0})
    assert torch.count_nonzero(cache["head_outputs"][:, :, 0, :]) == 0

    def zero_neuron3(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        out[..., 3] = 0
        return out

    _, cache = model(x[:8], return_cache=True, interventions={"mlp_act": zero_neuron3})
    assert torch.count_nonzero(cache["mlp_act"][..., 3]) == 0


def test_attn_weights_intervention_changes_propagation(model: ModAddTransformer):
    x, _ = build_all_pairs(7)
    base = model(x[:8])

    def uniform_last(t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        out[:, :, 2, :] = out[:, :, 2, :].mean(dim=-1, keepdim=True)
        return out

    patched, cache = model(x[:8], return_cache=True, interventions={"attn_weights": uniform_last})
    assert torch.allclose(
        cache["attn_weights"][:, :, 2, 0],
        cache["attn_weights"][:, :, 2, 1],
        atol=1e-6,
    )
    assert not torch.allclose(base, patched)


def test_forward_validation(model: ModAddTransformer):
    with pytest.raises(ValueError):
        model(torch.zeros(4, 2, dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.zeros(4, 3, dtype=torch.float32))


def test_checkpoint_roundtrip(tmp_path, small_config: ModAddConfig):
    torch.manual_seed(0)
    model = ModAddTransformer(small_config)
    train_config = {"seed": 0, "train_fraction": 0.5, "label_mode": "clean"}
    path = tmp_path / "step_000005.pt"
    save_checkpoint(path, model, epoch=5, train_config=train_config)

    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["epoch"] == 5
    assert raw["p"] == 7
    assert raw["model_config"]["p"] == 7
    assert raw["train_config"] == train_config
    assert set(raw["model_state_dict"]) == EXPECTED_STATE_KEYS

    loaded, ckpt = load_model_from_checkpoint(path, device="cpu")
    assert not loaded.training
    assert ckpt["epoch"] == 5
    x, _ = build_all_pairs(7)
    assert torch.allclose(loaded(x), model(x), atol=1e-6)

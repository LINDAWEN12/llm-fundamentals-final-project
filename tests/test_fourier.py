from __future__ import annotations

import csv
import json
import math

import pytest
import torch

from analysis.fourier import (
    analyze_heads,
    analyze_neurons,
    apply_fourier_logit_mask,
    build_key_mode_mask,
    detect_key_frequencies,
    fourier_frequencies,
    fourier_power_spectrum,
    real_fourier_basis,
    select_head_candidates,
    select_neuron_candidates,
)
from analysis.patching import apply_fourier_mask
from scripts.run_fourier import main as run_fourier_main
from scripts.run_progress import main as run_progress_main
from tests.contract_mock import (
    ModAddConfig,
    ModAddTransformer,
    make_split,
    save_checkpoint,
    save_split,
)


@pytest.fixture()
def model() -> ModAddTransformer:
    torch.manual_seed(0)
    return ModAddTransformer(ModAddConfig(p=7, d_model=16, n_heads=2, d_mlp=32))


def test_fourier_basis_is_orthonormal_and_parseval():
    p = 7
    freqs, cos_b, sin_b = real_fourier_basis(p)
    assert freqs.tolist() == [1, 2, 3]
    assert cos_b.shape == (3, p) and sin_b.shape == (3, p)
    eye = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(cos_b @ cos_b.T, eye, atol=1e-10)
    assert torch.allclose(sin_b @ sin_b.T, eye, atol=1e-10)
    assert torch.allclose(cos_b @ sin_b.T, torch.zeros(3, 3, dtype=torch.float64), atol=1e-10)
    mean_vec = torch.full((p,), 1.0 / math.sqrt(p), dtype=torch.float64)
    assert torch.allclose(cos_b @ mean_vec, torch.zeros(3, dtype=torch.float64), atol=1e-10)

    torch.manual_seed(1)
    matrix = torch.randn(p, 5, dtype=torch.float64)
    spectrum = fourier_power_spectrum(matrix, p)
    assert torch.allclose(
        spectrum["power"].sum() + spectrum["power_zero"],
        spectrum["total_power"],
        atol=1e-9,
    )


def test_fourier_mask_restricted_excluded_and_c_compatibility():
    p = 7
    key_frequencies = [2]
    a = torch.arange(p, dtype=torch.float64).repeat_interleave(p)
    b = torch.arange(p, dtype=torch.float64).repeat(p)
    c = torch.arange(p, dtype=torch.float64)
    angles = 2.0 * math.pi * 2.0 * (a[:, None] + b[:, None] - c[None, None, :]) / p
    grid = torch.cos(angles).reshape(p, p, p)
    assert torch.allclose(grid.mean(dim=(0, 1)), torch.zeros(p, dtype=torch.float64), atol=1e-10)

    restricted = apply_fourier_logit_mask(grid, p, key_frequencies, "restricted")
    excluded = apply_fourier_logit_mask(grid, p, key_frequencies, "excluded")
    assert torch.allclose(restricted, grid, atol=1e-9)
    assert torch.allclose(excluded, torch.zeros_like(grid), atol=1e-9)

    # restricted + excluded - mean == original for arbitrary grids
    torch.manual_seed(2)
    random_grid = torch.randn(p, p, p, dtype=torch.float64)
    mean = random_grid.mean(dim=(0, 1), keepdim=True)
    rebuilt = (
        apply_fourier_logit_mask(random_grid, p, key_frequencies, "restricted")
        + apply_fourier_logit_mask(random_grid, p, key_frequencies, "excluded")
        - mean
    )
    assert torch.allclose(rebuilt, random_grid, atol=1e-9)

    # Same diagonal-mode convention as C's causal Fourier ablation
    c_restricted = apply_fourier_mask(random_grid, p, key_frequencies, "restricted")
    c_excluded = apply_fourier_mask(random_grid, p, key_frequencies, "excluded")
    assert torch.allclose(
        apply_fourier_logit_mask(random_grid, p, key_frequencies, "restricted"),
        c_restricted,
        atol=1e-8,
    )
    assert torch.allclose(
        apply_fourier_logit_mask(random_grid, p, key_frequencies, "excluded"),
        c_excluded,
        atol=1e-8,
    )
    assert build_key_mode_mask(p, key_frequencies, "restricted")[0, 0].item()
    assert build_key_mode_mask(p, key_frequencies, "excluded")[0, 0].item()


def test_detect_key_frequencies_modes_and_ranges(model: ModAddTransformer):
    result = detect_key_frequencies(model, 7, top_k=2)
    assert len(result["key_frequencies"]) == 2
    assert result["key_frequencies"] == sorted(set(result["key_frequencies"]))
    assert all(1 <= k <= 3 for k in result["key_frequencies"])
    assert result["method"] == "neuron_logit_top2"
    assert result["source"] == "neuron_logit"
    assert 0.0 <= result["gini"] <= 1.0

    threshold_result = detect_key_frequencies(model, 7, threshold_ratio=0.05, max_frequencies=4)
    keys = threshold_result["key_frequencies"]
    assert keys and keys == sorted(set(keys))
    assert all(1 <= k <= 3 for k in keys)
    assert len(keys) <= 4
    assert threshold_result["method"].startswith("neuron_logit_threshold")
    with pytest.raises(ValueError):
        detect_key_frequencies(model, 7, source="unknown")


def test_analyze_heads_and_neurons_smoke(model: ModAddTransformer):
    key_frequencies = [1, 2]
    heads = analyze_heads(model, 7, key_frequencies)
    assert len(heads) == 2
    for head in heads:
        matrix = torch.tensor(head["mean_attention"])
        assert matrix.shape == (3, 3)
        assert torch.allclose(matrix.sum(dim=-1), torch.ones(3), atol=1e-5)
        assert 0.0 <= head["key_frequency_fraction"] <= 1.0
        assert 0.0 <= head["diagonal_fraction"] <= 1.0
        assert head["logit_contribution_rms"] >= 0.0
    candidates = select_head_candidates(heads)
    assert {c["head"] for c in candidates} == {0, 1}
    assert [c["rank"] for c in candidates] == [1, 2]
    assert all(c["layer"] == 0 and c["evidence"] for c in candidates)

    neurons = analyze_neurons(model, 7, key_frequencies)
    assert neurons["n_neurons"] == 32
    assert len(neurons["neurons"]) == 32
    for neuron in neurons["neurons"]:
        assert 1 <= neuron["wl_frequency"] <= 3
        assert 1 <= neuron["act_frequency"] <= 3
        assert 0.0 <= neuron["active_fraction"] <= 1.0
        assert 0.0 <= neuron["wl_concentration"] <= 1.0 + 1e-6
    neuron_candidates = select_neuron_candidates(neurons, key_frequencies, top_n=5)
    assert len(neuron_candidates) <= 5
    assert all(c["frequency"] in key_frequencies and c["evidence"] for c in neuron_candidates)


def test_run_fourier_cli_mock(tmp_path):
    torch.manual_seed(0)
    model = ModAddTransformer(ModAddConfig(p=7, d_model=16, n_heads=2, d_mlp=32))
    checkpoint_path = tmp_path / "step_000000.pt"
    save_checkpoint(checkpoint_path, model, epoch=0)
    output_dir = tmp_path / "results" / "mock_run"
    figures_dir = tmp_path / "figures" / "mock_run"

    code = run_fourier_main(
        [
            "--checkpoint",
            str(checkpoint_path),
            "--run-id",
            "mock_run",
            "--model-module",
            "tests.contract_mock",
            "--device",
            "cpu",
            "--top-k",
            "2",
            "--output-dir",
            str(output_dir),
            "--figures-dir",
            str(figures_dir),
        ]
    )
    assert code == 0

    key_data = json.loads((output_dir / "key_frequencies.json").read_text(encoding="utf-8"))
    assert key_data["p"] == 7
    assert key_data["run_id"] == "mock_run"
    assert key_data["top_k"] == 2
    keys = key_data["key_frequencies"]
    assert len(keys) == 2 and keys == sorted(set(keys))
    assert all(1 <= k <= 3 for k in keys)
    assert key_data["method"] == "neuron_logit_top2"
    assert key_data["source"] == "neuron_logit"
    assert len(key_data["spectrum"]) == 3

    hypotheses = json.loads((output_dir / "circuit_hypotheses.json").read_text(encoding="utf-8"))
    assert hypotheses["run_id"] == "mock_run"
    assert hypotheses["key_frequencies"] == keys
    assert len(hypotheses["head_candidates"]) == 2
    assert all({"layer", "head", "evidence"} <= set(h) for h in hypotheses["head_candidates"])
    assert all({"index", "frequency", "evidence"} <= set(n) for n in hypotheses["neuron_candidates"])
    assert hypotheses["notes"]

    for name in ("fourier_spectrum.csv", "head_fourier.csv", "neuron_frequency.csv"):
        assert (output_dir / name).exists()
    with (output_dir / "neuron_frequency.csv").open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 32
    for name in (
        "fourier_spectrum.png",
        "neuron_frequency.png",
        "attention_patterns.png",
        "circuit_diagram.png",
    ):
        assert (figures_dir / name).exists()


def test_run_progress_cli_mock(tmp_path):
    torch.manual_seed(0)
    p = 7
    checkpoint_dir = tmp_path / "checkpoints" / "mock_run"
    checkpoint_dir.mkdir(parents=True)
    for epoch in (0, 1000):
        torch.manual_seed(epoch)
        model = ModAddTransformer(ModAddConfig(p=p, d_model=16, n_heads=2, d_mlp=32))
        save_checkpoint(checkpoint_dir / f"step_{epoch:06d}.pt", model, epoch=epoch)
    train_idx, test_idx = make_split(p, train_fraction=0.5, seed=0)
    split_path = tmp_path / "results" / "mock_run" / "split.npz"
    split_path.parent.mkdir(parents=True)
    save_split(split_path, train_idx, test_idx)
    metrics_path = split_path.parent / "metrics.csv"
    metrics_path.write_text(
        "epoch,train_loss,train_acc,test_loss,test_acc,grad_norm,weight_l2,elapsed_sec\n"
        "0,1.9,0.2,1.9,0.2,0.1,1.0,0.0\n"
        "1000,0.1,0.95,0.2,0.9,0.1,1.0,1.0\n",
        encoding="utf-8",
    )
    key_path = split_path.parent / "key_frequencies.json"
    key_path.write_text(
        json.dumps(
            {
                "p": p,
                "key_frequencies": [1, 2],
                "method": "synthetic_test",
                "source": "synthetic_test",
            }
        ),
        encoding="utf-8",
    )
    output_csv = tmp_path / "progress" / "progress_measures.csv"
    summary_out = tmp_path / "progress" / "progress_summary.json"
    figure = tmp_path / "progress" / "progress_measures.png"

    code = run_progress_main(
        [
            "--run-id",
            "mock_run",
            "--checkpoints-dir",
            str(checkpoint_dir),
            "--split",
            str(split_path),
            "--key-frequencies",
            str(key_path),
            "--metrics",
            str(metrics_path),
            "--model-module",
            "tests.contract_mock",
            "--device",
            "cpu",
            "--output-csv",
            str(output_csv),
            "--summary-out",
            str(summary_out),
            "--figure",
            str(figure),
        ]
    )
    assert code == 0
    with output_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["epoch"] == "0" and rows[1]["epoch"] == "1000"
    for row in rows:
        for key in (
            "total_train_loss",
            "restricted_test_loss",
            "excluded_test_loss",
            "restricted_test_acc",
            "excluded_test_acc",
            "key_mode_variance_fraction",
        ):
            assert math.isfinite(float(row[key]))
        assert row["n_key_frequencies"] == "2"
    assert rows[1]["metrics_test_loss"] == "0.2"
    assert figure.exists()

    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["run_id"] == "mock_run"
    assert summary["p"] == p
    assert summary["key_frequencies"] == [1, 2]
    assert summary["grokking_epoch"] == 1000
    assert summary["n_checkpoints"] == 2

    # Missing key_frequencies.json falls back to auto-detection from the final checkpoint
    missing_key_path = tmp_path / "missing_keys.json"
    code = run_progress_main(
        [
            "--run-id",
            "mock_run",
            "--checkpoints-dir",
            str(checkpoint_dir),
            "--split",
            str(split_path),
            "--key-frequencies",
            str(missing_key_path),
            "--metrics",
            str(metrics_path),
            "--model-module",
            "tests.contract_mock",
            "--device",
            "cpu",
            "--output-csv",
            str(tmp_path / "fallback" / "progress.csv"),
            "--summary-out",
            str(tmp_path / "fallback" / "summary.json"),
            "--no-figure",
        ]
    )
    assert code == 0
    assert missing_key_path.exists()
    generated = json.loads(missing_key_path.read_text(encoding="utf-8"))
    assert generated["p"] == p
    assert generated["key_frequencies"] == sorted(set(generated["key_frequencies"]))
    assert all(1 <= k <= 3 for k in generated["key_frequencies"])

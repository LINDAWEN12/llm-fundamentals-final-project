from __future__ import annotations

import csv
import json

import torch

from scripts.run_causal import main as run_causal_main
from scripts.run_induction import main as run_induction_main
from tests.contract_mock import (
    ModAddConfig,
    ModAddTransformer,
    make_split,
    save_checkpoint,
    save_split,
)


def test_run_induction_cli_tiny(tmp_path):
    output_dir = tmp_path / "induction"
    code = run_induction_main(
        [
            "--model-name",
            "tiny-gpt2",
            "--num-sequences",
            "4",
            "--half-length",
            "4",
            "--seed",
            "0",
            "--top-k",
            "2",
            "--random-heads",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    json_path = output_dir / "induction.json"
    assert json_path.exists()
    result = json.loads(json_path.read_text(encoding="utf-8"))
    assert result["model_name"] == "tiny-gpt2"
    assert result["num_layers"] == 2 and result["num_heads"] == 2
    assert len(result["top_heads"]) == 2
    assert len(result["ablations"]) == 3
    assert (output_dir / "ablation.csv").exists()
    assert (output_dir / "heatmap.png").exists()
    assert (output_dir / "summary.md").exists()

    with (output_dir / "ablation.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert set(rows[0]) == {
        "layer",
        "head",
        "is_random_control",
        "baseline_loss",
        "ablated_loss",
        "loss_increase",
        "induction_score",
    }


def test_run_causal_cli_mock(tmp_path):
    torch.manual_seed(0)
    p = 7
    model = ModAddTransformer(ModAddConfig(p=p, d_model=16, n_heads=2, d_mlp=32))
    checkpoint_path = tmp_path / "step_000000.pt"
    save_checkpoint(checkpoint_path, model)
    train_idx, test_idx = make_split(p, train_fraction=0.5, seed=0)
    split_path = tmp_path / "split.npz"
    save_split(split_path, train_idx, test_idx)
    key_path = tmp_path / "key_frequencies.json"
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
    circuit_path = tmp_path / "circuit_hypotheses.json"
    circuit_path.write_text(
        json.dumps(
            {
                "run_id": "mock_run",
                "p": p,
                "neuron_candidates": [
                    {"index": 0, "frequency": 1, "evidence": "synthetic"},
                    {"index": 1, "frequency": 2, "evidence": "synthetic"},
                ],
            }
        ),
        encoding="utf-8",
    )
    neuron_frequency_path = tmp_path / "neuron_frequency.csv"
    lines = ["index,wl_frequency,wl_amplitude"]
    for index in range(model.config.d_mlp):
        lines.append(f"{index},{1 if index % 2 == 0 else 2},{1.0 if index < 4 else 0.1}")
    neuron_frequency_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_dir = tmp_path / "causal"

    code = run_causal_main(
        [
            "--checkpoint",
            str(checkpoint_path),
            "--run-id",
            "mock_run",
            "--split",
            str(split_path),
            "--key-frequencies",
            str(key_path),
            "--circuit-hypotheses",
            str(circuit_path),
            "--neuron-frequency",
            str(neuron_frequency_path),
            "--output-dir",
            str(output_dir),
            "--model-module",
            "tests.contract_mock",
            "--device",
            "cpu",
            "--max-patching-samples",
            "8",
            "--neuron-indices",
            "0,1,2,3",
        ]
    )
    assert code == 0
    for name in ("ablation.csv", "controls.csv", "patching.csv", "summary.json"):
        assert (output_dir / name).exists()

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["p"] == p
    assert summary["key_frequencies"] == [1, 2]
    assert summary["n_ablation_rows"] > 0
    assert summary["n_control_rows"] > 0
    assert summary["n_patching_rows"] > 0
    assert summary["n_patching_pairs"] == 8

    with (output_dir / "ablation.csv").open(encoding="utf-8") as f:
        ablation = list(csv.DictReader(f))
    assert any(row["component"] == "fourier" and row["index"] == "restricted" for row in ablation)
    group_rows = [row for row in ablation if row["component"] == "mlp_neuron_group"]
    assert group_rows
    assert {"top_candidates", "frequency_1", "frequency_2"}.issubset(
        {row["index"] for row in group_rows}
    )
    with (output_dir / "controls.csv").open(encoding="utf-8") as f:
        controls = list(csv.DictReader(f))
    assert {
        "random_head",
        "random_neuron",
        "random_neuron_group",
    }.issubset({row["control_type"] for row in controls})
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["neuron_groups"]
    with (output_dir / "patching.csv").open(encoding="utf-8") as f:
        patching = list(csv.DictReader(f))
    assert patching
    assert "effect" in patching[0]
    assert {row["component"] for row in patching} >= {"attn_out", "head_outputs"}

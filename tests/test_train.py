from __future__ import annotations

import csv
import json
import math

import numpy as np
import torch

from scripts.train_modadd import main as train_cli_main
from src.data import make_split
from src.model import load_model_from_checkpoint
from src.train import METRIC_FIELDS, train_run

TINY_CONFIG = {
    "p": 7,
    "d_model": 16,
    "n_heads": 2,
    "d_mlp": 32,
    "seq_len": 3,
    "attention_scale": True,
    "train_fraction": 0.5,
    "label_mode": "clean",
    "epochs": 6,
    "lr": 0.01,
    "weight_decay": 1.0,
    "metric_every": 2,
    "checkpoint_every": 3,
    "seed": 0,
    "device": "cpu",
}


def read_metrics(path):
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return reader.fieldnames, list(reader)


def test_train_run_contract_outputs(tmp_path):
    summary = train_run(
        TINY_CONFIG,
        run_id="tiny_run",
        root=tmp_path,
        overrides={"device": "cpu"},
    )
    results_dir = tmp_path / "results" / "tiny_run"
    ckpt_dir = tmp_path / "checkpoints" / "tiny_run"

    assert (results_dir / "metrics.csv").exists()
    assert (results_dir / "split.npz").exists()
    assert (results_dir / "config.json").exists()
    assert (results_dir / "run_summary.json").exists()
    assert summary["run_id"] == "tiny_run"

    fieldnames, rows = read_metrics(results_dir / "metrics.csv")
    assert fieldnames == METRIC_FIELDS
    assert [int(row["epoch"]) for row in rows] == [0, 2, 4, 6]
    for row in rows:
        for key in ("train_loss", "test_loss", "grad_norm", "weight_l2", "elapsed_sec"):
            assert math.isfinite(float(row[key]))
        assert 0.0 <= float(row["train_acc"]) <= 1.0
        assert 0.0 <= float(row["test_acc"]) <= 1.0
    assert float(rows[0]["grad_norm"]) == 0.0
    assert float(rows[-1]["weight_l2"]) > 0.0
    assert float(rows[-1]["elapsed_sec"]) >= float(rows[0]["elapsed_sec"])

    for epoch in (0, 3, 6):
        assert (ckpt_dir / f"step_{epoch:06d}.pt").exists()

    raw = torch.load(ckpt_dir / "step_000006.pt", map_location="cpu", weights_only=True)
    assert raw["epoch"] == 6
    assert raw["p"] == 7
    assert set(raw["model_config"]) >= {"p", "d_model", "n_heads", "d_mlp", "seq_len", "attention_scale"}
    assert {"seed", "train_fraction", "label_mode"} <= set(raw["train_config"])
    assert raw["train_config"]["seed"] == 0
    assert raw["train_config"]["train_fraction"] == 0.5
    assert raw["train_config"]["label_mode"] == "clean"

    model, ckpt = load_model_from_checkpoint(ckpt_dir / "step_000006.pt", device="cpu")
    assert ckpt["epoch"] == 6
    assert model.config.p == 7

    arrays = np.load(results_dir / "split.npz")
    expected_train, expected_test = make_split(7, train_fraction=0.5, seed=0)
    assert np.array_equal(arrays["train_idx"], expected_train)
    assert np.array_equal(arrays["test_idx"], expected_test)

    config = json.loads((results_dir / "config.json").read_text(encoding="utf-8"))
    assert config["run_id"] == "tiny_run"
    assert config["n_train"] == len(expected_train)
    assert config["n_test"] == len(expected_test)


def test_train_run_is_deterministic(tmp_path):
    summary_a = train_run(TINY_CONFIG, run_id="det_a", root=tmp_path / "a", overrides={"device": "cpu"})
    summary_b = train_run(TINY_CONFIG, run_id="det_b", root=tmp_path / "b", overrides={"device": "cpu"})
    assert summary_a["final"]["train_loss"] == summary_b["final"]["train_loss"]
    assert summary_a["final"]["test_loss"] == summary_b["final"]["test_loss"]
    ckpt_a = torch.load(
        tmp_path / "a" / "checkpoints" / "det_a" / "step_000006.pt",
        map_location="cpu",
        weights_only=True,
    )
    ckpt_b = torch.load(
        tmp_path / "b" / "checkpoints" / "det_b" / "step_000006.pt",
        map_location="cpu",
        weights_only=True,
    )
    for key in ckpt_a["model_state_dict"]:
        assert torch.equal(ckpt_a["model_state_dict"][key], ckpt_b["model_state_dict"][key])


def test_train_cli(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(TINY_CONFIG), encoding="utf-8")
    code = train_cli_main(
        [
            "--config",
            str(config_path),
            "--run-id",
            "cli_run",
            "--epochs",
            "3",
            "--metric-every",
            "1",
            "--checkpoint-every",
            "2",
            "--seed",
            "1",
            "--device",
            "cpu",
            "--output-root",
            str(tmp_path),
        ]
    )
    assert code == 0
    results_dir = tmp_path / "results" / "cli_run"
    _, rows = read_metrics(results_dir / "metrics.csv")
    assert [int(row["epoch"]) for row in rows] == [0, 1, 2, 3]
    assert (tmp_path / "checkpoints" / "cli_run" / "step_000000.pt").exists()
    assert (tmp_path / "checkpoints" / "cli_run" / "step_000002.pt").exists()
    assert (tmp_path / "checkpoints" / "cli_run" / "step_000003.pt").exists()
    raw = torch.load(
        tmp_path / "checkpoints" / "cli_run" / "step_000003.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert raw["train_config"]["seed"] == 1

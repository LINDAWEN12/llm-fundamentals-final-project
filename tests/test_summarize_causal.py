from __future__ import annotations

import csv
import json

import pytest

from scripts.summarize_causal import condition_from_run_id, main, summarize_causal


def _write_run(root, run_id="modadd_p113_seed0"):
    causal = root / run_id / "causal"
    causal.mkdir(parents=True)
    (causal / "summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "p": 113,
                "baseline": {"accuracy": 1.0, "loss": 0.0001},
                "fourier_metrics": {
                    "baseline": {"accuracy": 1.0, "loss": 0.0001},
                    "restricted": {"accuracy": 1.0, "loss": 0.00006},
                    "excluded": {"accuracy": 0.01, "loss": 9.6},
                },
                "n_ablation_rows": 20,
                "n_control_rows": 5,
                "n_patching_rows": 3,
            }
        ),
        encoding="utf-8",
    )
    with (causal / "ablation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["component", "index", "eval_split", "metric", "baseline", "ablated", "delta"],
        )
        writer.writeheader()
        for component, index, delta in (
            ("head", "3", 10.0),
            ("head", "2", 5.0),
            ("attention", "all", 20.0),
            ("mlp", "all", 4.0),
            ("mlp_neuron_group", "significant_ge_10pct_max", 3.0),
            ("mlp_neuron_group", "top_candidates", 0.2),
        ):
            writer.writerow(
                {
                    "component": component,
                    "index": index,
                    "eval_split": "test",
                    "metric": "loss",
                    "baseline": 0.0001,
                    "ablated": 0.0001 + delta,
                    "delta": delta,
                }
            )
    with (causal / "patching.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "component", "index", "positions", "clean_loss", "corrupt_loss",
                "patched_loss", "clean_acc", "corrupt_acc", "patched_acc",
                "effect", "effect_loss", "effect_accuracy",
            ],
        )
        writer.writeheader()
        for component in ("attn_out", "mlp_act", "mlp_out"):
            writer.writerow(
                {
                    "component": component,
                    "index": "all",
                    "positions": "last",
                    "clean_loss": 0.0,
                    "corrupt_loss": 29.0,
                    "patched_loss": 0.0,
                    "clean_acc": 1.0,
                    "corrupt_acc": 0.0,
                    "patched_acc": 1.0,
                    "effect": 29.0,
                    "effect_loss": 29.0,
                    "effect_accuracy": 1.0,
                }
            )


def test_condition_labels():
    assert condition_from_run_id("modadd_p113_seed0") == "baseline"
    assert condition_from_run_id("modadd_p113_df20_seed0") == "data_fraction=0.2"
    assert condition_from_run_id("modadd_p113_wd0p1_seed0") == "wd=0.1"
    assert condition_from_run_id("modadd_p53_wd5_seed0") == "P=53 wd=5"
    assert condition_from_run_id("modadd_p113_shuffled_seed0") == "shuffled-label"
    assert condition_from_run_id("modadd_p31_smoke") == "P=31 smoke"


def test_summarize_and_cli(tmp_path):
    _write_run(tmp_path)
    records = summarize_causal(tmp_path)
    assert len(records) == 1
    row = records[0]
    assert row["run_id"] == "modadd_p113_seed0"
    assert row["condition"] == "baseline"
    assert row["top_head"] == "3"
    assert row["top_head_loss_delta"] == pytest.approx(10.0)
    assert row["attention_all_loss_delta"] == pytest.approx(20.0)
    assert row["significant_neuron_group_loss_delta"] == pytest.approx(3.0)
    assert row["patch_attn_out_last_acc_effect"] == pytest.approx(1.0)

    out_csv = tmp_path / "summary.csv"
    out_md = tmp_path / "summary.md"
    code = main(
        [
            "--results-root",
            str(tmp_path),
            "--output-csv",
            str(out_csv),
            "--output-md",
            str(out_md),
        ]
    )
    assert code == 0
    assert out_csv.exists() and out_md.exists()
    assert "Fourier restricted acc" in out_md.read_text(encoding="utf-8")

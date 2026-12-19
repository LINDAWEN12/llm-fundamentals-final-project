from __future__ import annotations

import json

import pytest

from scripts.aggregate_induction import aggregate_runs, main


def _run(seed: int, baseline: float, scores, ablations):
    return {
        "model_name": "test-model",
        "revision": "rev",
        "num_sequences": 4,
        "half_length": 4,
        "seed": seed,
        "baseline_induction_loss": baseline,
        "induction_scores": scores,
        "ablations": ablations,
    }


def test_aggregate_runs_mean_std_and_controls():
    runs = [
        _run(
            0,
            1.0,
            [[1.0, 0.1], [0.2, 0.3]],
            [
                {"layer": 0, "head": 0, "is_random_control": False, "loss_increase": 0.2, "induction_score": 1.0},
                {"layer": 0, "head": 1, "is_random_control": True, "loss_increase": 0.05, "induction_score": 0.1},
            ],
        ),
        _run(
            1,
            2.0,
            [[0.8, 0.2], [0.1, 0.4]],
            [
                {"layer": 0, "head": 0, "is_random_control": False, "loss_increase": 0.4, "induction_score": 0.8},
                {"layer": 1, "head": 1, "is_random_control": True, "loss_increase": 0.15, "induction_score": 0.4},
            ],
        ),
    ]
    result = aggregate_runs(runs, top_k=2)
    assert result["num_runs"] == 2
    assert result["seeds"] == [0, 1]
    assert result["baseline_induction_loss"]["mean"] == pytest.approx(1.5)
    assert result["top_heads_by_mean_induction_score"][0]["layer"] == 0
    assert result["top_heads_by_mean_induction_score"][0]["head"] == 0
    assert result["top_heads_by_mean_induction_score"][0]["mean_score"] == pytest.approx(0.9)
    head = next(row for row in result["head_ablation"] if (row["layer"], row["head"]) == (0, 0))
    assert head["n_runs"] == 2
    assert head["mean_loss_increase"] == pytest.approx(0.3)
    assert result["random_control_loss_increase"]["n"] == 2
    assert result["random_control_loss_increase"]["mean"] == pytest.approx(0.1)


def test_aggregate_rejects_duplicate_seeds():
    run = _run(0, 1.0, [[1.0, 0.1], [0.2, 0.3]], [])
    with pytest.raises(ValueError):
        aggregate_runs([run, run])


def test_aggregate_cli(tmp_path):
    runs = [
        _run(0, 1.0, [[1.0, 0.1], [0.2, 0.3]], []),
        _run(1, 2.0, [[0.8, 0.2], [0.1, 0.4]], []),
    ]
    paths = []
    for index, run in enumerate(runs):
        path = tmp_path / f"run_{index}.json"
        path.write_text(json.dumps(run), encoding="utf-8")
        paths.append(str(path))
    output_json = tmp_path / "summary.json"
    output_md = tmp_path / "summary.md"
    code = main(
        ["--inputs", *paths, "--output-json", str(output_json), "--output-md", str(output_md)]
    )
    assert code == 0
    result = json.loads(output_json.read_text(encoding="utf-8"))
    assert result["num_runs"] == 2
    assert output_md.exists()
    assert "mean induction score" in output_md.read_text(encoding="utf-8")

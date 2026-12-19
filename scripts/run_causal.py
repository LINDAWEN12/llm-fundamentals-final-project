"""Run C's causal verification on a modular-addition checkpoint.

Inputs follow docs/接口契约.md:
- checkpoint: checkpoints/{run_id}/step_{epoch:06d}.pt
- split: results/{run_id}/split.npz
- key frequencies: results/{run_id}/key_frequencies.json (optional for Fourier rows)

Outputs:
- results/{run_id}/causal/ablation.csv
- results/{run_id}/causal/controls.csv
- results/{run_id}/causal/patching.csv
- results/{run_id}/causal/summary.json
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from analysis.patching import (  # noqa: E402
    ablation_metrics,
    ablation_rows,
    activation_patching_table,
    component_ablation_table,
    evaluate,
    fourier_ablation_metrics,
    head_ablation_table,
    load_split_indices,
    make_corrupt_pairs,
    neuron_ablation_table,
    split_tensors,
)

ABLATION_FIELDS = ["component", "index", "eval_split", "metric", "baseline", "ablated", "delta"]
CONTROL_FIELDS = ["control_type"] + ABLATION_FIELDS
PATCHING_FIELDS = [
    "component",
    "index",
    "positions",
    "clean_loss",
    "corrupt_loss",
    "patched_loss",
    "clean_acc",
    "corrupt_acc",
    "patched_acc",
    "effect",
    "effect_loss",
    "effect_accuracy",
]


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_neuron_indices(value: str) -> list[int] | None:
    if value.strip().lower() == "all":
        return None
    return [int(part) for part in value.split(",") if part.strip()]


def load_key_frequencies(path: Path, p: int) -> tuple[list[int], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "p" in data and int(data["p"]) != p:
        raise ValueError(f"key_frequencies p={data['p']} does not match model p={p}")
    values = data.get("key_frequencies")
    if not isinstance(values, list) or not values:
        raise ValueError("key_frequencies.json must contain a non-empty 'key_frequencies' list")
    key_frequencies = sorted({int(value) for value in values})
    return key_frequencies, data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--key-frequencies", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-module", default="src.model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--max-patching-samples", type=int, default=256)
    parser.add_argument("--neuron-indices", default="all")
    parser.add_argument("--offset", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    module = importlib.import_module(args.model_module)
    model, checkpoint = module.load_model_from_checkpoint(args.checkpoint, device=device)
    p = int(checkpoint.get("p", model.config.p))
    run_id = args.run_id or Path(args.checkpoint).parent.name

    split_path = (
        Path(args.split)
        if args.split
        else ROOT / "results" / run_id / "split.npz"
    )
    if not split_path.exists():
        raise FileNotFoundError(
            f"split file not found: {split_path}. Ask A for results/{run_id}/split.npz "
            "or pass --split explicitly."
        )
    train_idx, test_idx = load_split_indices(str(split_path), device=device)
    data = split_tensors(p, train_idx, test_idx, device=device)
    eval_x, eval_y = data["test_x"], data["test_y"]
    if args.max_eval_samples is not None:
        n = min(args.max_eval_samples, len(eval_x))
        eval_x, eval_y = eval_x[:n], eval_y[:n]
        test_idx_eval = data["test_idx"][:n]
    else:
        test_idx_eval = data["test_idx"]

    baseline = evaluate(model, eval_x, eval_y)
    ablation_rows_all: list[dict[str, Any]] = []
    ablation_rows_all += head_ablation_table(model, eval_x, eval_y, baseline=baseline, eval_split="test")
    ablation_rows_all += component_ablation_table(model, eval_x, eval_y, baseline=baseline, eval_split="test")
    ablation_rows_all += neuron_ablation_table(
        model,
        eval_x,
        eval_y,
        neuron_indices=parse_neuron_indices(args.neuron_indices),
        baseline=baseline,
        eval_split="test",
    )

    key_path = (
        Path(args.key_frequencies)
        if args.key_frequencies
        else ROOT / "results" / run_id / "key_frequencies.json"
    )
    key_frequencies: list[int] | None = None
    key_payload: dict[str, Any] | None = None
    fourier_metrics: dict[str, dict[str, float]] | None = None
    if key_path.exists():
        key_frequencies, key_payload = load_key_frequencies(key_path, p)
        fourier_metrics = fourier_ablation_metrics(
            model,
            p,
            key_frequencies,
            eval_idx=test_idx_eval,
            device=device,
        )
        for mode in ("restricted", "excluded"):
            for metric in ("loss", "accuracy"):
                ablation_rows_all.append(
                    {
                        "component": "fourier",
                        "index": mode,
                        "eval_split": "test",
                        "metric": metric,
                        "baseline": float(fourier_metrics["baseline"][metric]),
                        "ablated": float(fourier_metrics[mode][metric]),
                        "delta": float(fourier_metrics[mode][metric] - fourier_metrics["baseline"][metric]),
                    }
                )
    else:
        print(f"WARNING: key frequencies not found at {key_path}; skipping Fourier rows")

    # Random-component controls.
    control_rows: list[dict[str, Any]] = []
    generator = torch.Generator().manual_seed(args.seed + 1000)
    n_heads = int(model.config.n_heads)
    n_random_heads = min(5, n_heads)
    head_order = torch.randperm(n_heads, generator=generator)[:n_random_heads].tolist()
    for head in head_order:
        result = ablation_metrics(model, eval_x, eval_y, "head", int(head), baseline=baseline)
        for row in ablation_rows(result, eval_split="test"):
            row["control_type"] = "random_head"
            control_rows.append(row)

    d_mlp = int(model.config.d_mlp)
    n_random_neurons = min(20, d_mlp)
    neuron_order = torch.randperm(d_mlp, generator=generator)[:n_random_neurons].tolist()
    for neuron in neuron_order:
        result = ablation_metrics(model, eval_x, eval_y, "mlp_neuron", int(neuron), baseline=baseline)
        for row in ablation_rows(result, eval_split="test"):
            row["control_type"] = "random_neuron"
            control_rows.append(row)

    # Activation patching on clean/corrupt test pairs.
    patching_rows: list[dict[str, Any]] = []
    n_patch = min(args.max_patching_samples, len(data["test_x"]))
    if n_patch > 0:
        clean_x = data["test_x"][:n_patch]
        clean_y = data["test_y"][:n_patch]
        corrupt_x, _ = make_corrupt_pairs(clean_x, clean_y, p, offset=args.offset)
        patching_rows = activation_patching_table(
            model,
            clean_x,
            clean_y,
            corrupt_x,
            positions=("last", "all"),
            include_heads=True,
        )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "results" / run_id / "causal"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "ablation.csv", ablation_rows_all, ABLATION_FIELDS)
    write_csv(output_dir / "controls.csv", control_rows, CONTROL_FIELDS)
    write_csv(output_dir / "patching.csv", patching_rows, PATCHING_FIELDS)

    loss_rows = sorted(
        (row for row in ablation_rows_all if row["metric"] == "loss"),
        key=lambda row: row["delta"],
        reverse=True,
    )
    accuracy_rows = sorted(
        (row for row in ablation_rows_all if row["metric"] == "accuracy"),
        key=lambda row: row["delta"],
    )
    patching_top = sorted(
        patching_rows,
        key=lambda row: row["effect_loss"],
        reverse=True,
    )

    summary = {
        "run_id": run_id,
        "checkpoint": str(args.checkpoint),
        "p": p,
        "model_module": args.model_module,
        "device": device,
        "eval_split": "test",
        "n_eval_pairs": int(len(eval_x)),
        "n_patching_pairs": int(n_patch),
        "baseline": baseline,
        "n_heads": n_heads,
        "d_mlp": d_mlp,
        "key_frequencies_file": str(key_path) if key_frequencies is not None else None,
        "key_frequencies": key_frequencies,
        "key_frequencies_metadata": key_payload,
        "fourier_metrics": fourier_metrics,
        "definitions": {
            "ablation_delta": "ablated - baseline; positive loss delta = harm, negative accuracy delta = drop",
            "patching_effect": "corrupt - patched; positive loss/accuracy effect = recovery toward clean",
            "corrupt_input": f"b -> (b + {args.offset}) mod p; clean label retained for patching evaluation",
        },
        "top_loss_ablation": loss_rows[:10],
        "top_accuracy_ablation": accuracy_rows[:10],
        "top_patching_by_effect_loss": patching_top[:10],
        "n_ablation_rows": len(ablation_rows_all),
        "n_control_rows": len(control_rows),
        "n_patching_rows": len(patching_rows),
        "notes": [
            "Random head and random neuron controls are included in controls.csv.",
            "Shuffled-label control requires a separately trained shuffled-label checkpoint from A.",
            "Fourier rows are omitted when key_frequencies.json is absent.",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(
        f"[causal] run_id={run_id} p={p} baseline loss={baseline['loss']:.5f} "
        f"acc={baseline['accuracy']:.4f} rows={len(ablation_rows_all)}"
    )
    print(f"saved: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

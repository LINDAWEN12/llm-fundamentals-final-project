"""Aggregate multiple induction-probe runs (e.g. seeds) into a summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def aggregate_runs(runs: Sequence[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    if not runs:
        raise ValueError("at least one run is required")
    model_names = {run.get("model_name") for run in runs}
    revisions = {run.get("revision") for run in runs}
    if len(model_names) != 1:
        raise ValueError(f"runs have different model_name values: {model_names}")
    if len(revisions) != 1:
        raise ValueError(f"runs have different revisions: {revisions}")
    seeds = [int(run["seed"]) for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    if len({int(run["num_sequences"]) for run in runs}) != 1:
        raise ValueError("runs have different num_sequences")
    if len({int(run["half_length"]) for run in runs}) != 1:
        raise ValueError("runs have different half_length")

    scores = np.asarray([run["induction_scores"] for run in runs], dtype=np.float64)
    mean_scores = scores.mean(axis=0)
    std_scores = scores.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean_scores)

    num_layers, num_heads = mean_scores.shape
    flat_mean = mean_scores.reshape(-1)
    k = min(int(top_k), flat_mean.size)
    order = np.argsort(-flat_mean)[:k]
    top_heads: list[dict[str, Any]] = []
    for idx in order:
        idx = int(idx)
        layer, head = divmod(idx, num_heads)
        top_heads.append(
            {
                "layer": layer,
                "head": head,
                "mean_score": float(flat_mean[idx]),
                "std_score": float(std_scores[layer, head]),
                "per_seed_scores": [float(scores[s, layer, head]) for s in range(len(runs))],
            }
        )

    baseline_losses = [float(run["baseline_induction_loss"]) for run in runs]
    records: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for run in runs:
        for row in run.get("ablations", []):
            key = (int(row["layer"]), int(row["head"]))
            records.setdefault(key, []).append(row)

    head_ablation: list[dict[str, Any]] = []
    for (layer, head), rows in records.items():
        increases = [float(row["loss_increase"]) for row in rows]
        score_values = [float(row["induction_score"]) for row in rows]
        head_ablation.append(
            {
                "layer": layer,
                "head": head,
                "n_runs": len(rows),
                "n_top_selections": sum(not bool(row["is_random_control"]) for row in rows),
                "n_random_controls": sum(bool(row["is_random_control"]) for row in rows),
                "mean_loss_increase": float(np.mean(increases)),
                "std_loss_increase": _std(increases),
                "mean_induction_score": float(np.mean(score_values)),
            }
        )
    head_ablation.sort(key=lambda row: row["mean_loss_increase"], reverse=True)

    random_rows = [
        row for run in runs for row in run.get("ablations", []) if bool(row["is_random_control"])
    ]
    random_increases = [float(row["loss_increase"]) for row in random_rows]

    return {
        "model_name": next(iter(model_names)),
        "revision": next(iter(revisions)),
        "num_runs": len(runs),
        "seeds": seeds,
        "num_sequences": int(runs[0]["num_sequences"]),
        "half_length": int(runs[0]["half_length"]),
        "baseline_induction_loss": {
            "per_seed": baseline_losses,
            "mean": float(np.mean(baseline_losses)),
            "std": _std(baseline_losses),
        },
        "top_heads_by_mean_induction_score": top_heads,
        "head_ablation": head_ablation,
        "random_control_loss_increase": {
            "n": len(random_increases),
            "mean": float(np.mean(random_increases)) if random_increases else 0.0,
            "std": _std(random_increases),
        },
        "notes": [
            "Induction probe only; no language-model training.",
            "Each seed uses independent random token sequences.",
            "Head ablation zeroes the head slice before the attention output projection.",
            "A high attention score does not by itself establish a causal role.",
        ],
    }


def write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        f"# Induction probe across {result['num_runs']} runs: {result['model_name']}",
        "",
        f"- revision: `{result['revision']}`",
        f"- seeds: {result['seeds']}",
        f"- sequences per run: {result['num_sequences']}",
        f"- half length: {result['half_length']}",
        f"- baseline induction loss: mean {result['baseline_induction_loss']['mean']:.6f} "
        f"± {result['baseline_induction_loss']['std']:.6f}",
        "",
        "## Top heads by mean induction score",
        "",
        "| layer | head | mean score | std | per-seed |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in result["top_heads_by_mean_induction_score"]:
        lines.append(
            f"| {row['layer']} | {row['head']} | {row['mean_score']:.6f} | "
            f"{row['std_score']:.6f} | {row['per_seed_scores']} |"
        )
    lines += [
        "",
        "## Head ablations (heads selected in at least one run)",
        "",
        "| layer | head | n runs | n top | n random | mean loss increase | std | mean score |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["head_ablation"]:
        lines.append(
            f"| {row['layer']} | {row['head']} | {row['n_runs']} | {row['n_top_selections']} | "
            f"{row['n_random_controls']} | {row['mean_loss_increase']:.6f} | "
            f"{row['std_loss_increase']:.6f} | {row['mean_induction_score']:.6f} |"
        )
    lines += [
        "",
        "## Random-head controls",
        "",
        f"- n: {result['random_control_loss_increase']['n']}",
        f"- mean loss increase: {result['random_control_loss_increase']['mean']:.6f}",
        f"- std: {result['random_control_loss_increase']['std']:.6f}",
        "",
        "## Notes",
        "",
    ]
    lines += [f"- {note}" for note in result["notes"]]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args(argv)

    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.inputs]
    result = aggregate_runs(runs, top_k=args.top_k)
    first_dir = Path(args.inputs[0]).resolve().parent
    output_json = Path(args.output_json) if args.output_json else first_dir / "seeds_summary.json"
    output_md = Path(args.output_md) if args.output_md else first_dir / "seeds_summary.md"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(result, output_md)
    print(f"wrote {output_json}")
    print(f"wrote {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

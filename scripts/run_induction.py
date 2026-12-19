"""Run the induction-head probe and save JSON / CSV / heatmap / summary."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

from analysis.induction import analyze_induction, load_model  # noqa: E402


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def plot_heatmaps(result: dict[str, Any], path: Path) -> None:
    scores = torch.tensor(result["induction_scores"], dtype=torch.float32)
    prev = torch.tensor(result["previous_token_scores"], dtype=torch.float32)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, matrix, title in (
        (axes[0], scores, "Induction score"),
        (axes[1], prev, "Previous-token score"),
    ):
        image = ax.imshow(matrix.numpy(), aspect="auto", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_yticks(range(matrix.shape[0]))
        fig.colorbar(image, ax=ax)
    fig.suptitle(
        f"{result['model_name']} · L={result['half_length']} · n={result['num_sequences']}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_summary(result: dict[str, Any], path: Path) -> None:
    lines = [
        f"# Induction head probe: {result['model_name']}",
        "",
        f"- revision: `{result.get('revision')}`",
        f"- resolved revision: `{result.get('resolved_revision')}`",
        f"- sequences: {result['num_sequences']}",
        f"- half length: {result['half_length']} (total {2 * result['half_length']})",
        f"- seed: {result['seed']}",
        f"- device: {result['device']}",
        f"- baseline induction loss: {result['baseline_induction_loss']:.6f}",
        "",
        "## Top induction heads",
        "",
        "| rank | layer | head | induction score |",
        "| --- | --- | --- | --- |",
    ]
    for rank, item in enumerate(result["top_heads"], start=1):
        lines.append(
            f"| {rank} | {item['layer']} | {item['head']} | {item['score']:.6f} |"
        )
    lines += [
        "",
        "## Head ablations",
        "",
        "| layer | head | random control | baseline loss | ablated loss | loss increase |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["ablations"]:
        lines.append(
            f"| {row['layer']} | {row['head']} | {row['is_random_control']} | "
            f"{row['baseline_loss']:.6f} | {row['ablated_loss']:.6f} | {row['loss_increase']:.6f} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- No language-model training; inference and head ablations only.",
        "- Induction score: mean attention from the second occurrence of a token",
        "  to the token that followed its first occurrence.",
        "- Head ablation zeroes the head slice before the attention output projection.",
        "- `tiny-gpt2` uses random weights and exists only for code-path tests.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--num-sequences", type=int, default=32)
    parser.add_argument("--half-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--random-heads", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    model = load_model(args.model_name, device=device, revision=args.revision)
    result = analyze_induction(
        model,
        num_sequences=args.num_sequences,
        half_length=args.half_length,
        seed=args.seed,
        top_k=args.top_k,
        random_heads=args.random_heads,
        device=device,
    )
    result.update(
        {
            "model_name": args.model_name,
            "revision": args.revision,
            "resolved_revision": getattr(model.config, "_commit_hash", None),
            "device": device,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        }
    )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else ROOT / "results" / "llm_induction" / safe_name(args.model_name)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "induction.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ablation_fields = [
        "layer",
        "head",
        "is_random_control",
        "baseline_loss",
        "ablated_loss",
        "loss_increase",
        "induction_score",
    ]
    with (output_dir / "ablation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ablation_fields)
        writer.writeheader()
        for row in result["ablations"]:
            writer.writerow({key: row[key] for key in ablation_fields})

    if not args.no_plot:
        plot_heatmaps(result, output_dir / "heatmap.png")
    write_summary(result, output_dir / "summary.md")

    print(
        f"[{args.model_name}] baseline induction loss={result['baseline_induction_loss']:.6f} "
        f"top={result['top_heads'][:3]}"
    )
    print(f"saved: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

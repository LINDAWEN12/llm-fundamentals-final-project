"""Progress measures (restricted / excluded loss) over a checkpoint trajectory.

For each checkpoint ``checkpoints/{run_id}/step_{epoch:06d}.pt`` computes the
total, restricted and excluded loss / accuracy on the train and test splits
(the 2D Fourier mask uses the key frequencies from
``results/{run_id}/key_frequencies.json``) and writes:

- results/{run_id}/progress_measures.csv
- results/{run_id}/progress_summary.json
- figures/{run_id}/progress_measures.png

Example:
    python scripts/run_progress.py --run-id modadd_p113_seed0
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.fourier import (  # noqa: E402
    all_pair_logits_grid,
    detect_key_frequencies,
    evaluate_fourier_metrics,
)

PROGRESS_FIELDS = [
    "epoch",
    "n_key_frequencies",
    "total_train_loss",
    "total_test_loss",
    "restricted_train_loss",
    "restricted_test_loss",
    "excluded_train_loss",
    "excluded_test_loss",
    "total_train_acc",
    "total_test_acc",
    "restricted_train_acc",
    "restricted_test_acc",
    "excluded_train_acc",
    "excluded_test_acc",
    "key_mode_variance_fraction",
    "metrics_train_loss",
    "metrics_test_loss",
    "metrics_train_acc",
    "metrics_test_acc",
]

STEP_RE = re.compile(r"step_(\d+)\.pt$")


def display_path(path: Path, root: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_metrics(path: Path) -> dict[int, dict[str, float]]:
    if not path.exists():
        return {}
    rows: dict[int, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            epoch = int(float(row["epoch"]))
            rows[epoch] = {
                key: float(row[key])
                for key in ("train_loss", "test_loss", "train_acc", "test_acc")
                if key in row
            }
    return rows


def find_grokking_epoch(metrics: dict[int, dict[str, float]]) -> int | None:
    for epoch in sorted(metrics):
        row = metrics[epoch]
        if row.get("train_acc", 0.0) >= 0.9 and row.get("test_acc", 0.0) >= 0.9:
            return epoch
    return None


def discover_checkpoints(checkpoints_dir: Path, epochs: list[int] | None) -> list[tuple[int, Path]]:
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoints_dir}")
    indexed: dict[int, Path] = {}
    for path in checkpoints_dir.glob("step_*.pt"):
        match = STEP_RE.search(path.name)
        if match:
            indexed[int(match.group(1))] = path
    if not indexed:
        raise FileNotFoundError(f"no step_*.pt checkpoints in {checkpoints_dir}")
    if epochs is not None:
        missing = [e for e in epochs if e not in indexed]
        if missing:
            raise FileNotFoundError(f"checkpoints not found for epochs: {missing}")
        return [(e, indexed[e]) for e in sorted(epochs)]
    return [(e, indexed[e]) for e in sorted(indexed)]


def load_split(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    arrays = np.load(path)
    train_idx = torch.as_tensor(arrays["train_idx"], dtype=torch.long)
    test_idx = torch.as_tensor(arrays["test_idx"], dtype=torch.long)
    return train_idx, test_idx


def write_key_frequencies_fallback(
    path: Path,
    run_id: str,
    p: int,
    checkpoint_label: str,
    selection: dict[str, Any],
) -> None:
    payload = {
        "p": p,
        "run_id": run_id,
        "checkpoint": checkpoint_label,
        "key_frequencies": selection["key_frequencies"],
        "method": selection["method"],
        "source": selection["source"],
        "gini": float(selection["gini"]),
        "n_key_frequencies": len(selection["key_frequencies"]),
        "notes": "Auto-detected by scripts/run_progress.py because key_frequencies.json was missing.",
    }
    if selection["top_k"] is not None:
        payload["top_k"] = int(selection["top_k"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def plot_progress(
    path: Path,
    run_id: str,
    rows: list[dict[str, Any]],
    key_frequencies: list[int],
    grokking_epoch: int | None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in rows]
    positive = [e if e > 0 else 1 for e in epochs]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    ax = axes[0]
    ax.plot(positive, [r["total_train_loss"] for r in rows], label="train total", color="#7f7f7f", linestyle="--")
    ax.plot(positive, [r["total_test_loss"] for r in rows], label="test total", color="#1f77b4")
    ax.plot(positive, [r["restricted_test_loss"] for r in rows], label="test restricted", color="#2ca02c")
    ax.plot(positive, [r["excluded_test_loss"] for r in rows], label="test excluded", color="#d62728")
    ax.set_xscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("loss decomposition (test split)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(positive, [r["total_train_acc"] for r in rows], label="train total", color="#7f7f7f", linestyle="--")
    ax.plot(positive, [r["total_test_acc"] for r in rows], label="test total", color="#1f77b4")
    ax.plot(positive, [r["restricted_test_acc"] for r in rows], label="test restricted", color="#2ca02c")
    ax.plot(positive, [r["excluded_test_acc"] for r in rows], label="test excluded", color="#d62728")
    ax.set_xscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("accuracy decomposition (test split)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(positive, [r["key_mode_variance_fraction"] for r in rows], label="key-mode variance fraction", color="#9467bd")
    ax.set_xscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("fraction of logit variance")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Fourier key-mode fraction of logits")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    if grokking_epoch is not None:
        for axis in axes:
            axis.axvline(max(grokking_epoch, 1), color="#ff7f0e", linestyle=":", linewidth=1.4, label="grokking epoch")

    fig.suptitle(
        f"{run_id}: progress measures (key frequencies {key_frequencies}; "
        f"grokking epoch={grokking_epoch})",
        y=1.02,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--checkpoints-dir", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--key-frequencies", default=None)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--model-module", default="src.model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", default=None, help="comma-separated epoch list; default: all checkpoints")
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--figure", default=None)
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--threshold-ratio", type=float, default=0.05)
    parser.add_argument("--max-frequencies", type=int, default=8)
    args = parser.parse_args(argv)

    checkpoints_dir = (
        Path(args.checkpoints_dir)
        if args.checkpoints_dir
        else ROOT / "checkpoints" / (args.run_id or "")
    )
    run_id = args.run_id or checkpoints_dir.name
    if not run_id:
        raise ValueError("--run-id (or --checkpoints-dir) is required")

    split_path = Path(args.split) if args.split else ROOT / "results" / run_id / "split.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"split not found: {split_path}")
    key_path = (
        Path(args.key_frequencies)
        if args.key_frequencies
        else ROOT / "results" / run_id / "key_frequencies.json"
    )
    metrics_path = Path(args.metrics) if args.metrics else ROOT / "results" / run_id / "metrics.csv"
    output_csv = Path(args.output_csv) if args.output_csv else ROOT / "results" / run_id / "progress_measures.csv"
    summary_out = (
        Path(args.summary_out)
        if args.summary_out
        else ROOT / "results" / run_id / "progress_summary.json"
    )
    figure_path = Path(args.figure) if args.figure else ROOT / "figures" / run_id / "progress_measures.png"

    epochs_filter = (
        [int(part) for part in args.epochs.split(",") if part.strip()]
        if args.epochs
        else None
    )
    checkpoints = discover_checkpoints(checkpoints_dir, epochs_filter)
    train_idx, test_idx = load_split(split_path)
    metrics = load_metrics(metrics_path)
    module = importlib.import_module(args.model_module)

    if key_path.exists():
        payload = json.loads(key_path.read_text(encoding="utf-8"))
        key_frequencies = sorted({int(v) for v in payload["key_frequencies"]})
        if "p" in payload and checkpoints:
            _, ckpt0 = module.load_model_from_checkpoint(checkpoints[0][1], device=args.device)
            p0 = int(ckpt0.get("p", ckpt0["model_config"]["p"]))
            if int(payload["p"]) != p0:
                raise ValueError(f"key_frequencies p={payload['p']} does not match model p={p0}")
        key_source = "file"
    else:
        _model, last_ckpt = module.load_model_from_checkpoint(checkpoints[-1][1], device=args.device)
        p_last = int(last_ckpt.get("p", last_ckpt["model_config"]["p"]))
        selection = detect_key_frequencies(
            _model,
            p_last,
            threshold_ratio=args.threshold_ratio,
            max_frequencies=args.max_frequencies,
        )
        key_frequencies = selection["key_frequencies"]
        checkpoint_label = display_path(checkpoints[-1][1])
        write_key_frequencies_fallback(key_path, run_id, p_last, checkpoint_label, selection)
        key_source = "auto_detected_from_final_checkpoint"
        print(f"[progress] WARNING: {key_path} missing; auto-detected key frequencies {key_frequencies}")

    rows: list[dict[str, Any]] = []
    p_value: int | None = None
    for index, (epoch, checkpoint_path) in enumerate(checkpoints):
        model, checkpoint = module.load_model_from_checkpoint(checkpoint_path, device=args.device)
        p = int(checkpoint.get("p", model.config.p))
        p_value = p
        grid = all_pair_logits_grid(model, p, device=args.device)
        result = evaluate_fourier_metrics(
            grid, p, train_idx=train_idx, test_idx=test_idx, key_frequencies=key_frequencies
        )
        metric_row = metrics.get(epoch, {})
        row: dict[str, Any] = {
            "epoch": int(epoch),
            "n_key_frequencies": int(len(key_frequencies)),
            "key_mode_variance_fraction": float(result["key_mode_variance_fraction"]),
            "metrics_train_loss": metric_row.get("train_loss", ""),
            "metrics_test_loss": metric_row.get("test_loss", ""),
            "metrics_train_acc": metric_row.get("train_acc", ""),
            "metrics_test_acc": metric_row.get("test_acc", ""),
        }
        for variant in ("total", "restricted", "excluded"):
            for split_name in ("train", "test"):
                metrics_split = result[variant][split_name]
                row[f"{variant}_{split_name}_loss"] = float(metrics_split["loss"])
                row[f"{variant}_{split_name}_acc"] = float(metrics_split["accuracy"])
        rows.append(row)
        if index == 0 or (index + 1) % 10 == 0 or index == len(checkpoints) - 1:
            print(
                f"[progress] epoch={epoch} test total/restricted/excluded loss="
                f"{row['total_test_loss']:.4g}/{row['restricted_test_loss']:.4g}/"
                f"{row['excluded_test_loss']:.4g} acc test total={row['total_test_acc']:.3f}"
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=PROGRESS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    grokking_epoch = find_grokking_epoch(metrics)
    summary = {
        "run_id": run_id,
        "p": p_value,
        "key_frequencies": key_frequencies,
        "key_frequencies_file": display_path(key_path),
        "key_frequencies_source": key_source,
        "split": display_path(split_path),
        "checkpoints_dir": display_path(checkpoints_dir),
        "n_checkpoints": len(rows),
        "epochs": [row["epoch"] for row in rows],
        "grokking_epoch": grokking_epoch,
        "definitions": {
            "restricted": "logits keep input mean + diagonal modes (k,k),(-k,-k) for key frequencies",
            "excluded": "logits remove those diagonal modes, keep input mean and all other modes",
            "key_mode_variance_fraction": "||restricted - mean||^2 / ||total - mean||^2 over the full p^2 grid",
            "grokking_epoch": "first metrics.csv epoch with train_acc>=0.9 and test_acc>=0.9",
        },
        "final": rows[-1] if rows else None,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_figure and rows:
        plot_progress(figure_path, run_id, rows, key_frequencies, grokking_epoch)
        print(f"[progress] figure {figure_path}")
    print(f"[progress] saved {output_csv} and {summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

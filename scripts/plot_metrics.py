"""Plot train/test accuracy and loss curves from results/{run_id}/metrics.csv.

Example:
    python scripts/plot_metrics.py --run-id modadd_p113_seed0
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_metrics(path: Path) -> dict[str, list[float]]:
    columns = ["epoch", "train_loss", "train_acc", "test_loss", "test_acc"]
    data: dict[str, list[float]] = {key: [] for key in columns}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for key in columns:
                data[key].append(float(row[key]))
    return data


def plot_run(run_id: str, root: Path) -> Path:
    metrics_path = root / "results" / run_id / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics not found: {metrics_path}")
    data = load_metrics(metrics_path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = data["epoch"]

    axes[0].plot(epochs, data["train_acc"], label="train acc")
    axes[0].plot(epochs, data["test_acc"], label="test acc")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_title(f"{run_id}: accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, data["train_loss"], label="train loss")
    axes[1].plot(epochs, data["test_loss"], label="test loss")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].set_title(f"{run_id}: loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path = root / "figures" / run_id / "metrics.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action="append", required=True, help="repeatable")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)
    for run_id in args.run_id:
        output = plot_run(run_id, root)
        print(f"[plot] saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

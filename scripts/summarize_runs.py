"""Summarize all A runs (baseline / factor grid) from results/{run_id}/.

Example:
    python scripts/summarize_runs.py
Writes results/experiment_summary.csv and results/experiment_summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIELDS = [
    "run_id",
    "p",
    "seed",
    "train_fraction",
    "weight_decay",
    "label_mode",
    "epochs",
    "final_train_acc",
    "final_test_acc",
    "final_test_loss",
    "min_test_loss",
    "grok_epoch",
    "elapsed_sec",
]


def read_rows(metrics_path: Path) -> list[dict[str, float]]:
    with metrics_path.open(newline="", encoding="utf-8") as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def summarize_run(results_dir: Path) -> dict:
    config_path = results_dir / "config.json"
    metrics_path = results_dir / "metrics.csv"
    if not config_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(f"incomplete run directory: {results_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rows = read_rows(metrics_path)
    final = rows[-1]

    # Grokking epoch: first logged epoch where train and test accuracy both >= 0.9.
    grok_epoch = None
    for row in rows:
        if row["train_acc"] >= 0.9 and row["test_acc"] >= 0.9:
            grok_epoch = int(row["epoch"])
            break

    return {
        "run_id": config.get("run_id", results_dir.name),
        "p": int(config["p"]),
        "seed": int(config["seed"]),
        "train_fraction": float(config["train_fraction"]),
        "weight_decay": float(config["weight_decay"]),
        "label_mode": config["label_mode"],
        "epochs": int(config["epochs"]),
        "final_train_acc": round(final["train_acc"], 4),
        "final_test_acc": round(final["test_acc"], 4),
        "final_test_loss": round(final["test_loss"], 4),
        "min_test_loss": round(min(row["test_loss"] for row in rows), 4),
        "grok_epoch": grok_epoch,
        "elapsed_sec": round(final["elapsed_sec"], 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--include-smoke", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.root)
    results_root = root / "results"
    summaries = []
    for results_dir in sorted(results_root.iterdir()):
        if not results_dir.is_dir() or not (results_dir / "metrics.csv").exists():
            continue
        if not args.include_smoke and results_dir.name in ("modadd_p31_smoke",):
            continue
        try:
            summaries.append(summarize_run(results_dir))
        except (KeyError, ValueError, FileNotFoundError) as exc:
            print(f"[summary] skip {results_dir.name}: {exc}")

    csv_path = results_root / "experiment_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)

    header = "| " + " | ".join(FIELDS) + " |"
    divider = "| " + " | ".join(["---"] * len(FIELDS)) + " |"
    lines = [header, divider]
    for row in summaries:
        lines.append("| " + " | ".join(str(row[key]) for key in FIELDS) + " |")
    md = "\n".join(lines) + "\n"
    (results_root / "experiment_summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"[summary] wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

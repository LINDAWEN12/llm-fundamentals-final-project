"""Summarize C's causal outputs across all runs into one CSV / Markdown table."""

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

FIELDS = [
    "run_id",
    "condition",
    "p",
    "baseline_test_acc",
    "baseline_test_loss",
    "fourier_restricted_acc",
    "fourier_excluded_acc",
    "fourier_restricted_loss",
    "fourier_excluded_loss",
    "attention_all_loss_delta",
    "mlp_all_loss_delta",
    "significant_neuron_group_loss_delta",
    "top_candidates_group_loss_delta",
    "top_head",
    "top_head_loss_delta",
    "patch_attn_out_last_acc_effect",
    "patch_mlp_act_last_acc_effect",
    "patch_mlp_out_last_acc_effect",
    "n_ablation_rows",
    "n_control_rows",
    "n_patching_rows",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _delta(rows: list[dict[str, str]], component: str, index: str | None, metric: str = "loss") -> float | None:
    for row in rows:
        if row.get("component") != component or row.get("metric") != metric:
            continue
        if index is not None and row.get("index") != index:
            continue
        try:
            return float(row["delta"])
        except (KeyError, TypeError, ValueError):
            return None
    return None


def _top_head(rows: list[dict[str, str]]) -> tuple[str | None, float | None]:
    best: tuple[int, float] | None = None
    for row in rows:
        if row.get("component") != "head" or row.get("metric") != "loss":
            continue
        try:
            index = int(row["index"])
            delta = float(row["delta"])
        except (KeyError, TypeError, ValueError):
            continue
        if best is None or delta > best[1]:
            best = (index, delta)
    if best is None:
        return None, None
    return str(best[0]), best[1]


def _patch_effect(rows: list[dict[str, str]], component: str, positions: str) -> float | None:
    for row in rows:
        if row.get("component") != component or row.get("positions") != positions:
            continue
        try:
            return float(row["effect_accuracy"])
        except (KeyError, TypeError, ValueError):
            return None
    return None


def condition_from_run_id(run_id: str) -> str:
    if "p31_smoke" in run_id:
        return "P=31 smoke"
    if "p53" in run_id:
        return "P=53 wd=5"
    if "shuffled" in run_id:
        return "shuffled-label"
    match = re.search(r"df(\d+)", run_id)
    if match:
        fraction = int(match.group(1)) / 100.0
        return f"data_fraction={fraction:g}"
    if "wd0p1" in run_id:
        return "wd=0.1"
    if "wd5" in run_id:
        return "wd=5"
    if re.search(r"modadd_p113_seed\d+", run_id):
        return "baseline"
    return "other"


def _condition_rank(condition: str) -> int:
    order = {
        "baseline": 0,
        "data_fraction=0.5": 1,
        "data_fraction=0.2": 2,
        "wd=0.1": 3,
        "wd=5": 4,
        "shuffled-label": 5,
        "P=53 wd=5": 6,
        "P=31 smoke": 7,
        "other": 8,
    }
    return order.get(condition, 8)


def summarize_causal(results_root: str | Path = "results") -> list[dict[str, Any]]:
    results_root = Path(results_root)
    records: list[dict[str, Any]] = []
    for summary_path in sorted(results_root.glob("*/causal/summary.json")):
        causal_dir = summary_path.parent
        run_dir_name = causal_dir.parent.name
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        ablation = _read_csv(causal_dir / "ablation.csv")
        patching = _read_csv(causal_dir / "patching.csv")
        run_id = summary.get("run_id", run_dir_name)
        condition = condition_from_run_id(run_id)
        fourier = summary.get("fourier_metrics") or {}
        top_head, top_head_delta = _top_head(ablation)
        baseline = summary.get("baseline") or {}
        record = {
            "run_id": run_id,
            "condition": condition,
            "p": summary.get("p"),
            "baseline_test_acc": baseline.get("accuracy"),
            "baseline_test_loss": baseline.get("loss"),
            "fourier_restricted_acc": (fourier.get("restricted") or {}).get("accuracy"),
            "fourier_excluded_acc": (fourier.get("excluded") or {}).get("accuracy"),
            "fourier_restricted_loss": (fourier.get("restricted") or {}).get("loss"),
            "fourier_excluded_loss": (fourier.get("excluded") or {}).get("loss"),
            "attention_all_loss_delta": _delta(ablation, "attention", "all"),
            "mlp_all_loss_delta": _delta(ablation, "mlp", "all"),
            "significant_neuron_group_loss_delta": _delta(
                ablation, "mlp_neuron_group", "significant_ge_10pct_max"
            ),
            "top_candidates_group_loss_delta": _delta(
                ablation, "mlp_neuron_group", "top_candidates"
            ),
            "top_head": top_head,
            "top_head_loss_delta": top_head_delta,
            "patch_attn_out_last_acc_effect": _patch_effect(patching, "attn_out", "last"),
            "patch_mlp_act_last_acc_effect": _patch_effect(patching, "mlp_act", "last"),
            "patch_mlp_out_last_acc_effect": _patch_effect(patching, "mlp_out", "last"),
            "n_ablation_rows": summary.get("n_ablation_rows"),
            "n_control_rows": summary.get("n_control_rows"),
            "n_patching_rows": summary.get("n_patching_rows"),
        }
        records.append(record)
    records.sort(key=lambda row: (_condition_rank(row["condition"]), str(row["run_id"])))
    return records


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(records: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Causal verification summary (C)",
        "",
        "> `attention/MLP loss Δ = ablated - baseline`; positive means ablation hurts.",
        "> `patch effect accuracy = patched - corrupt`; positive means recovery.",
        "> For failed runs (test acc near chance), negative ablation loss Δ is expected",
        "> because the baseline loss is already large; use baseline / Fourier columns instead.",
        "> `top head` is the head with the largest individual loss increase, not a claim",
        "> that it is the only circuit component. `h0 all` patching is a trivial input",
        "> restoration and is not used as a circuit claim.",
        "",
        "| run | condition | p | test acc | Fourier restricted acc | Fourier excluded acc | attention loss Δ | MLP loss Δ | significant neuron-group loss Δ | top head (loss Δ) | patch attn_out last acc effect |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in records:
        top_head = row["top_head"] if row["top_head"] is not None else "—"
        top_delta = _fmt(row["top_head_loss_delta"], 2)
        lines.append(
            f"| `{row['run_id']}` | {row['condition']} | {_fmt(row['p'], 0)} | "
            f"{_fmt(row['baseline_test_acc'], 4)} | {_fmt(row['fourier_restricted_acc'], 4)} | "
            f"{_fmt(row['fourier_excluded_acc'], 4)} | {_fmt(row['attention_all_loss_delta'], 2)} | "
            f"{_fmt(row['mlp_all_loss_delta'], 2)} | {_fmt(row['significant_neuron_group_loss_delta'], 2)} | "
            f"{top_head} ({top_delta}) | {_fmt(row['patch_attn_out_last_acc_effect'], 3)} |"
        )
    lines += [
        "",
        "Per-run details: `results/{run_id}/causal/{ablation,controls,patching,summary}.*`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args(argv)

    results_root = Path(args.results_root)
    records = summarize_causal(results_root)
    if not records:
        raise SystemExit(f"no causal summary files found under {results_root}")

    output_csv = Path(args.output_csv) if args.output_csv else results_root / "causal_summary.csv"
    output_md = Path(args.output_md) if args.output_md else results_root / "causal_summary.md"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in records:
            writer.writerow(row)
    write_markdown(records, output_md)
    print(f"wrote {output_csv} ({len(records)} runs)")
    print(f"wrote {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

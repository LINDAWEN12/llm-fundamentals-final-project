"""Run A's experiment matrix (smoke / baseline seeds / factor grid / controls).

Each run writes checkpoints/{run_id}/ and results/{run_id}/ as in docs/接口契约.md.
Completed runs are skipped unless --force is given.

Example:
    python scripts/run_experiments.py --suite all --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import train_run  # noqa: E402

BASELINE_CONFIG = "configs/p113_baseline.json"

# (run_id, config_path, overrides)
SUITES: dict[str, list[tuple[str, str, dict]]] = {
    "smoke": [
        ("modadd_p31_smoke", "configs/p31_smoke.json", {}),
    ],
    "baseline": [
        ("modadd_p113_seed0", BASELINE_CONFIG, {"seed": 0}),
        ("modadd_p113_seed1", BASELINE_CONFIG, {"seed": 1}),
        ("modadd_p113_seed2", BASELINE_CONFIG, {"seed": 2}),
    ],
    "factors": [
        ("modadd_p113_df20_seed0", BASELINE_CONFIG, {"seed": 0, "train_fraction": 0.2}),
        ("modadd_p113_df50_seed0", BASELINE_CONFIG, {"seed": 0, "train_fraction": 0.5}),
        ("modadd_p113_wd0p1_seed0", BASELINE_CONFIG, {"seed": 0, "weight_decay": 0.1}),
        ("modadd_p113_wd5_seed0", BASELINE_CONFIG, {"seed": 0, "weight_decay": 5.0}),
    ],
    "extra": [
        ("modadd_p113_shuffled_seed0", BASELINE_CONFIG, {"seed": 0, "label_mode": "shuffled"}),
        ("modadd_p53_wd5_seed0", "configs/p53_wd5.json", {"seed": 0}),
    ],
}
SUITE_ORDER = ("smoke", "baseline", "factors", "extra")


def load_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    return json.loads(config_path.read_text(encoding="utf-8"))


def run_is_complete(run_id: str, epochs: int, root: Path) -> bool:
    summary_path = root / "results" / run_id / "run_summary.json"
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return int(summary.get("epochs", -1)) == int(epochs) and summary.get("final") is not None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        default="all",
        choices=["all", "smoke", "baseline", "factors", "extra"],
    )
    parser.add_argument("--device", default=None, help="cpu / cuda / auto")
    parser.add_argument("--output-root", default=str(ROOT))
    parser.add_argument("--force", action="store_true", help="re-run even if the run is already complete")
    args = parser.parse_args(argv)

    root = Path(args.output_root)
    bundles = SUITE_ORDER if args.suite == "all" else (args.suite,)

    for suite in bundles:
        print(f"[experiments] suite={suite}", flush=True)
        for run_id, config_path, overrides in SUITES[suite]:
            base = load_config(config_path)
            merged = {**base, **overrides}
            epochs = int(merged.get("epochs", 40000))
            if not args.force and run_is_complete(run_id, epochs, root):
                print(f"[experiments] skip {run_id} (complete)", flush=True)
                continue
            run_overrides = dict(overrides)
            if args.device:
                run_overrides["device"] = args.device
            print(f"[experiments] start {run_id} overrides={run_overrides}", flush=True)
            train_run(base, run_id=run_id, root=root, overrides=run_overrides)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train one modular-addition run from a JSON config (A's main entry point).

Example:
    python scripts/train_modadd.py --config configs/p113_baseline.json --run-id modadd_p113_seed0 --seed 0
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to a JSON config file")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--p", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-fraction", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--label-mode", default=None, choices=["clean", "shuffled", "random"])
    parser.add_argument("--metric-every", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu / cuda / auto")
    parser.add_argument("--output-root", default=str(ROOT), help="repo root for results/ and checkpoints/")
    args = parser.parse_args(argv)

    base_config = {}
    if args.config:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        base_config = json.loads(config_path.read_text(encoding="utf-8"))

    overrides = {
        "p": args.p,
        "seed": args.seed,
        "epochs": args.epochs,
        "train_fraction": args.train_fraction,
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "label_mode": args.label_mode,
        "metric_every": args.metric_every,
        "checkpoint_every": args.checkpoint_every,
        "device": args.device,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    train_run(
        base_config,
        run_id=args.run_id,
        root=args.output_root,
        overrides=overrides,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Full-batch AdamW training for modular addition (A's training pipeline).

Outputs follow docs/接口契约.md:
    checkpoints/{run_id}/step_{epoch:06d}.pt
    results/{run_id}/metrics.csv
    results/{run_id}/split.npz
    results/{run_id}/config.json
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from src.data import apply_label_mode, build_all_pairs, make_split, save_split
from src.model import ModAddConfig, ModAddTransformer

ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIG_KEYS = ("p", "d_model", "n_heads", "d_mlp", "seq_len", "attention_scale")

DEFAULT_CONFIG: dict[str, Any] = {
    "p": 113,
    "d_model": 128,
    "n_heads": 4,
    "d_mlp": 512,
    "seq_len": 3,
    "attention_scale": True,
    "train_fraction": 0.3,
    "label_mode": "clean",
    "epochs": 40000,
    "lr": 1e-3,
    "weight_decay": 1.0,
    "metric_every": 100,
    "checkpoint_every": 1000,
    "seed": 0,
    "device": "auto",
}

METRIC_FIELDS = [
    "epoch",
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "grad_norm",
    "weight_l2",
    "elapsed_sec",
]


def merge_config(overrides: Mapping[str, Any] | None = None, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    if base:
        config.update(base)
    if overrides:
        config.update({k: v for k, v in overrides.items() if v is not None})
    return config


def resolve_device(device: str | None) -> torch.device:
    if device is None:
        device = "auto"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: str | Path,
    model: ModAddTransformer,
    epoch: int,
    train_config: Mapping[str, Any],
) -> None:
    """Save a weights_only=True compatible checkpoint (no custom classes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "p": int(model.config.p),
        "model_config": model.config.to_dict(),
        "train_config": {k: v for k, v in dict(train_config).items()},
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_split(
    model: ModAddTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    if was_training:
        model.train()
    return float(loss), float(acc)


def weight_l2(model: torch.nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        total += float(param.detach().pow(2).sum().item())
    return total


def grad_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().pow(2).sum().item())
    return math.sqrt(total)


def _metric_row(
    epoch: int,
    train_metrics: tuple[float, float],
    test_metrics: tuple[float, float],
    grad_norm_value: float,
    weight_l2_value: float,
    elapsed_sec: float,
) -> dict[str, Any]:
    train_loss, train_acc = train_metrics
    test_loss, test_acc = test_metrics
    return {
        "epoch": int(epoch),
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "grad_norm": float(grad_norm_value),
        "weight_l2": float(weight_l2_value),
        "elapsed_sec": float(elapsed_sec),
    }


def train_run(
    config: Mapping[str, Any] | None = None,
    run_id: str = "modadd_run",
    root: str | Path = ROOT,
    device: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    progress_every: int | None = None,
) -> dict[str, Any]:
    """Train one run and write metrics / split / checkpoints under ``root``."""
    if device is not None:
        overrides = {**(overrides or {}), "device": device}
    cfg = merge_config(overrides, config)
    cfg["device"] = str(resolve_device(cfg.get("device")))

    seed = int(cfg["seed"])
    p = int(cfg["p"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    train_fraction = float(cfg["train_fraction"])
    label_mode = str(cfg["label_mode"])
    metric_every = int(cfg["metric_every"])
    checkpoint_every = int(cfg["checkpoint_every"])
    if epochs < 1 or lr <= 0.0 or weight_decay < 0.0:
        raise ValueError("epochs must be >= 1, lr > 0, weight_decay >= 0")
    if metric_every < 1 or checkpoint_every < 1:
        raise ValueError("metric_every and checkpoint_every must be >= 1")
    if progress_every is None:
        progress_every = max(metric_every * 10, 1)

    root = Path(root)
    run_id = str(run_id)
    results_dir = root / "results" / run_id
    checkpoint_dir = root / "checkpoints" / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device_obj = torch.device(cfg["device"])

    # Seed before model init and split generation so the whole run is reproducible.
    seed_everything(seed)

    model_config = {key: cfg[key] for key in MODEL_CONFIG_KEYS}
    model = ModAddTransformer(ModAddConfig(**model_config)).to(device_obj)

    train_idx, test_idx = make_split(p, train_fraction=train_fraction, seed=seed)
    save_split(results_dir / "split.npz", train_idx, test_idx)

    all_x, all_y = build_all_pairs(p)
    labels = apply_label_mode(all_y, p, label_mode=label_mode, seed=seed)

    train_idx_t = torch.as_tensor(train_idx, dtype=torch.long)
    test_idx_t = torch.as_tensor(test_idx, dtype=torch.long)
    train_x = all_x[train_idx_t].to(device_obj)
    train_y = labels[train_idx_t].to(device_obj)
    test_x = all_x[test_idx_t].to(device_obj)
    test_y = labels[test_idx_t].to(device_obj)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Small, JSON-serialisable description of the run for reproducibility.
    run_config = {
        **cfg,
        "run_id": run_id,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_params": int(sum(param.numel() for param in model.parameters())),
    }
    (results_dir / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metrics_path = results_dir / "metrics.csv"
    train_config = {**cfg, "run_id": run_id}

    def log_metrics(
        writer: Any,
        epoch: int,
        grad_norm_value: float,
        elapsed: float,
    ) -> tuple[float, float, float, float]:
        train_metrics = evaluate_split(model, train_x, train_y)
        test_metrics = evaluate_split(model, test_x, test_y)
        row = _metric_row(
            epoch,
            train_metrics,
            test_metrics,
            grad_norm_value,
            weight_l2(model),
            elapsed,
        )
        writer.writerow(row)
        return row

    last_row: dict[str, Any] | None = None
    t0 = time.perf_counter()
    with metrics_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
        writer.writeheader()

        save_checkpoint(checkpoint_dir / "step_000000.pt", model, 0, train_config)
        last_row = log_metrics(writer, 0, 0.0, 0.0)
        fh.flush()
        print(
            f"[train] run_id={run_id} p={p} seed={seed} device={cfg['device']} "
            f"train={len(train_idx)} test={len(test_idx)} "
            f"epoch0 train_acc={last_row['train_acc']:.4f} test_acc={last_row['test_acc']:.4f}",
            flush=True,
        )

        for epoch in range(1, epochs + 1):
            model.train()
            logits = model(train_x)
            loss = F.cross_entropy(logits, train_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            should_log = (epoch % metric_every == 0) or (epoch == epochs)
            g_norm = grad_norm(model) if should_log else 0.0
            optimizer.step()

            if should_log:
                last_row = log_metrics(writer, epoch, g_norm, time.perf_counter() - t0)
                fh.flush()
                if epoch % progress_every == 0 or epoch == epochs:
                    print(
                        f"[train] {run_id} epoch={epoch}/{epochs} "
                        f"train_loss={last_row['train_loss']:.4f} train_acc={last_row['train_acc']:.4f} "
                        f"test_loss={last_row['test_loss']:.4f} test_acc={last_row['test_acc']:.4f} "
                        f"elapsed={last_row['elapsed_sec']:.1f}s",
                        flush=True,
                    )

            if epoch % checkpoint_every == 0 or epoch == epochs:
                save_checkpoint(
                    checkpoint_dir / f"step_{epoch:06d}.pt",
                    model,
                    epoch,
                    train_config,
                )

    elapsed = time.perf_counter() - t0

    summary = {
        "run_id": run_id,
        "p": p,
        "seed": seed,
        "train_fraction": train_fraction,
        "weight_decay": weight_decay,
        "label_mode": label_mode,
        "epochs": epochs,
        "elapsed_sec": float(elapsed),
        "final": last_row,
        "results_dir": str(results_dir),
        "checkpoint_dir": str(checkpoint_dir),
    }
    (results_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[train] done run_id={run_id} elapsed={elapsed:.1f}s "
        f"final train_acc={last_row['train_acc']:.4f} test_acc={last_row['test_acc']:.4f}",
        flush=True,
    )
    return summary

"""Modular-addition data, train/test split and label modes.

Ordering follows docs/接口契约.md §1.4: all p^2 pairs in row-major order with
``a`` as the outer index and ``b`` as the inner index; input ``[a, b, p]`` and
target ``(a + b) % p``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

LABEL_MODES = ("clean", "shuffled", "random")


def build_all_pairs(
    p: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.arange(p, dtype=torch.long).repeat_interleave(p)
    b = torch.arange(p, dtype=torch.long).repeat(p)
    x = torch.stack([a, b, torch.full_like(a, p)], dim=1)
    y = (a + b) % p
    return x.to(device), y.to(device)


def make_split(
    p: int,
    train_fraction: float = 0.3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    generator = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(p * p, generator=generator)
    n_train = int(p * p * train_fraction)
    return perm[:n_train].numpy().astype(np.int64), perm[n_train:].numpy().astype(np.int64)


def apply_label_mode(
    all_labels: torch.Tensor,
    p: int,
    label_mode: str = "clean",
    seed: int = 0,
) -> torch.Tensor:
    """Return labels for all p^2 pairs under the chosen label mode.

    - clean:    (a + b) % p
    - shuffled: deterministic permutation of the label vector (keeps the label
                multiset, breaks the a+b structure) - shuffled-label control.
    - random:   i.i.d. uniform labels in 0..p-1.
    """
    if label_mode == "clean":
        return all_labels
    if label_mode == "shuffled":
        generator = torch.Generator().manual_seed(int(seed) + 7919)
        perm = torch.randperm(all_labels.numel(), generator=generator)
        return all_labels[perm]
    if label_mode == "random":
        generator = torch.Generator().manual_seed(int(seed) + 104729)
        return torch.randint(0, p, all_labels.shape, generator=generator)
    raise ValueError(f"unknown label_mode={label_mode!r}; expected one of {LABEL_MODES}")


def save_split(path: str | Path, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        train_idx=np.asarray(train_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
    )


def load_split(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    arrays = np.load(path)
    return (
        np.asarray(arrays["train_idx"], dtype=np.int64),
        np.asarray(arrays["test_idx"], dtype=np.int64),
    )

from __future__ import annotations

import numpy as np
import torch

from src.data import (
    apply_label_mode,
    build_all_pairs,
    load_split,
    make_split,
    save_split,
)


def test_build_all_pairs_row_major_order():
    p = 5
    x, y = build_all_pairs(p)
    assert x.shape == (p * p, 3) and y.shape == (p * p,)
    # a is the outer index, b is the inner index.
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    assert torch.equal(x[:, 0], a)
    assert torch.equal(x[:, 1], b)
    assert torch.equal(x[:, 2], torch.full((p * p,), p))
    assert torch.equal(y, (a + b) % p)
    assert x[0].tolist() == [0, 0, p]
    assert x[1].tolist() == [0, 1, p]
    assert x[p].tolist() == [1, 0, p]


def test_make_split_properties():
    p = 113
    train_idx, test_idx = make_split(p, train_fraction=0.3, seed=0)
    assert train_idx.dtype == np.int64 and test_idx.dtype == np.int64
    assert len(train_idx) == int(p * p * 0.3)
    assert len(train_idx) + len(test_idx) == p * p
    combined = np.concatenate([train_idx, test_idx])
    assert np.array_equal(np.sort(combined), np.arange(p * p))
    assert len(np.intersect1d(train_idx, test_idx)) == 0


def test_make_split_deterministic_by_seed():
    first = make_split(31, train_fraction=0.5, seed=1)
    again = make_split(31, train_fraction=0.5, seed=1)
    other = make_split(31, train_fraction=0.5, seed=2)
    assert np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1])
    assert not np.array_equal(first[0], other[0])


def test_save_and_load_split(tmp_path):
    train_idx, test_idx = make_split(31, train_fraction=0.5, seed=0)
    path = tmp_path / "split.npz"
    save_split(path, train_idx, test_idx)
    arrays = np.load(path)
    assert set(arrays.files) == {"train_idx", "test_idx"}
    assert arrays["train_idx"].dtype == np.int64
    assert arrays["test_idx"].dtype == np.int64
    loaded_train, loaded_test = load_split(path)
    assert np.array_equal(loaded_train, train_idx)
    assert np.array_equal(loaded_test, test_idx)


def test_label_modes():
    p = 7
    _, y = build_all_pairs(p)
    clean = apply_label_mode(y, p, "clean", seed=0)
    assert torch.equal(clean, y)

    shuffled = apply_label_mode(y, p, "shuffled", seed=0)
    assert torch.equal(shuffled, apply_label_mode(y, p, "shuffled", seed=0))
    assert not torch.equal(shuffled, y)
    assert torch.equal(torch.sort(shuffled).values, torch.sort(y).values)

    random_labels = apply_label_mode(y, p, "random", seed=0)
    assert torch.equal(random_labels, apply_label_mode(y, p, "random", seed=0))
    assert int(random_labels.min()) >= 0 and int(random_labels.max()) < p
    assert not torch.equal(random_labels, y)

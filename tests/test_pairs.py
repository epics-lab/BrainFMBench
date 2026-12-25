"""Matched pairs: both people of a pair stay on the same side of every split, and incomplete pairs are left out."""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eval"))
from scorer import load_aligned, score  # noqa: E402


def _tables(tmp_path, n_pairs=60, unpaired=20, missing=0):
    rng = np.random.default_rng(0)
    n = 2 * n_pairs + unpaired
    ids = [f"S{i:03d}" for i in range(n)]
    pair = [i // 2 + 1 for i in range(2 * n_pairs)] + [None] * unpaired
    adhd = [i % 2 for i in range(2 * n_pairs)] + [None] * unpaired
    X = np.repeat(rng.normal(size=(n // 2, 5)), 2, axis=0)   # identical within a pair, so nothing to learn
    feats, labels = tmp_path / "feats.csv", tmp_path / "labels.csv"
    pd.concat([pd.DataFrame({"subject_id": ids}), pd.DataFrame(X).add_prefix("f")], axis=1)[missing:].to_csv(feats, index=False)
    pd.DataFrame({"subject_id": ids, "sex": [i // 2 % 2 for i in range(n)], "adhd": adhd, "pair": pair}).to_csv(labels, index=False)
    return str(feats), str(labels)


def test_pairs_never_cross_a_split(tmp_path):
    feats, labels = _tables(tmp_path)
    for probe in ("rf", "linear"):
        row = score(feats, labels, "X", "adhd", "m", probe)
        # twins get the same prediction: chance exactly when they are always together, below chance when split up
        assert np.allclose(row["cv_auc_values"] + row["test_auc_seeds"], 0.5)
        assert len(row["cv_auc_values"]) == 25 and len(row["test_auc_seeds"]) == 5


def test_incomplete_pairs_are_left_out(tmp_path):
    feats, labels = _tables(tmp_path, missing=1)
    _, X, y, n, pairs = load_aligned(feats, labels, "adhd")
    assert n == len(X) == len(y) == len(pairs) == 118 and y.sum() == 59


def test_other_tasks_use_everyone(tmp_path):
    feats, labels = _tables(tmp_path)
    *_, n, pairs = load_aligned(feats, labels, "sex")
    assert n == 140 and pairs is None

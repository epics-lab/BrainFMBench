"""score_folds: one probe per fold block, metrics averaged over folds."""
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eval"))
from scorer import score, score_folds  # noqa: E402


def _tables(tmp_path, n=80, d=4, folds=2):
    rng = np.random.default_rng(0)
    ids = [f"S{i:03d}" for i in range(n)]
    age = rng.uniform(8, 20, n)
    cols = {"subject_id": ids}
    for k in range(folds):
        X = rng.normal(size=(n, d)) + age[:, None] * (0.2 + 0.1 * k)
        for j in range(d):
            cols[f"fold{k}_{j}"] = X[:, j]
    feats = tmp_path / "feats.csv"
    labels = tmp_path / "labels.csv"
    pd.DataFrame(cols).to_csv(feats, index=False)
    pd.DataFrame({"subject_id": ids, "age": age}).to_csv(labels, index=False)
    return str(feats), str(labels)


def test_metric_is_mean_of_per_fold_metrics(tmp_path):
    feats, labels = _tables(tmp_path)
    per_fold = [score(feats, labels, "X", "age", "m", "linear", prefix=f"fold{k}_") for k in range(2)]
    row = score_folds(feats, labels, "X", "age", 2, "m", "linear")
    expected = np.mean([r["test_mae_mean"] for r in per_fold])
    assert abs(row["test_mae_mean"] - expected) < 1e-12
    assert row["test_mae_per_fold"] == [r["test_mae_mean"] for r in per_fold]
    assert row["folds"] == 2 and len(row["test_mae_seeds"]) == 5 and len(row["cv_mae_values"]) == 25


def test_single_block_matches_plain_score(tmp_path):
    feats, labels = _tables(tmp_path, folds=1)
    plain = tmp_path / "plain.csv"
    plain.write_text(open(feats).read().replace("fold0_", "f"))   # same numbers, plain column names
    a = score(str(plain), labels, "X", "age", "m", "linear")
    b = score_folds(feats, labels, "X", "age", 1, "m", "linear")
    assert a["test_mae_seeds"] == b["test_mae_seeds"] and a["cv_mae_values"] == b["cv_mae_values"]

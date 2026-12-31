"""scripts/paired_test.py: the scorer's own fold scores, one error per person, and a test that holds its level."""
import json
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eval"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from scorer import score  # noqa: E402
import paired_test as pt  # noqa: E402


def _tables(tmp_path, n=80, d=4):
    """A small deterministic fixture: model a sees age clearly, model b only weakly."""
    rng = np.random.default_rng(0)
    ids = [f"S{i:03d}" for i in range(n)]
    age = rng.uniform(8, 20, n)
    paths = {}
    for name, signal in (("a", 1.0), ("b", 0.1)):
        X = rng.normal(size=(n, d)) + signal * age[:, None]
        paths[name] = tmp_path / f"{name}.csv"
        pd.concat([pd.DataFrame({"subject_id": ids}), pd.DataFrame(X).add_prefix("f")], axis=1).to_csv(paths[name], index=False)
    paths["labels"] = tmp_path / "labels.csv"
    pd.DataFrame({"subject_id": ids, "age": age}).to_csv(paths["labels"], index=False)
    return {k: str(v) for k, v in paths.items()}


def test_fold_scores_match_the_scorer(tmp_path):
    t = _tables(tmp_path)
    row = score(t["a"], t["labels"], "X", "age", "a", "linear")
    _, X, y, _, _ = pt.load_aligned(t["a"], t["labels"], "age")
    errors, folds = pt.out_of_fold_errors(X, y.astype(float), "linear")
    assert folds == row["cv_mae_values"]
    assert errors.shape == (80, 5) and np.isnan(errors).sum() == 5 * 8   # 8 test people per seed are not validated


def test_each_person_counts_once():
    errors = np.array([[1.0, 3.0, np.nan], [2.0, np.nan, np.nan], [np.nan, np.nan, np.nan]])
    out = pt.per_person(errors)
    assert out[0] == 2.0 and out[1] == 2.0 and np.isnan(out[2])


def test_clear_difference_is_found(tmp_path):
    t = _tables(tmp_path)
    out = tmp_path / "out.json"
    code = pt.main(["X", "age", "a", "b", "--labels", t["labels"], "--features-a", t["a"], "--features-b", t["b"],
                    "--n-boot", "2000", "--n-perm", "2000", "--out", str(out)])
    r = json.loads(out.read_text())
    assert code == 0 and r["n_people"] == 80
    assert r["mae_diff"] < 0 and r["ci95"][1] < 0 and r["p_value"] < 0.01


def test_sign_flip_test_holds_its_level():
    rng = np.random.default_rng(1)
    ps = [pt.paired_stats(rng.normal(size=60), rng.normal(size=60), n_boot=200, n_perm=500, seed=i)["p_value"]
          for i in range(300)]
    assert 0.02 <= np.mean(np.array(ps) < 0.05) <= 0.09


def test_same_model_twice_shows_no_difference(tmp_path):
    t = _tables(tmp_path)
    _, X, y, _, _ = pt.load_aligned(t["a"], t["labels"], "age")
    e = pt.per_person(pt.out_of_fold_errors(X, y.astype(float), "linear")[0])
    r = pt.paired_stats(e, e.copy(), n_boot=200, n_perm=200)
    assert r["mae_diff"] == 0 and r["p_value"] == 1.0

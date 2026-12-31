#!/usr/bin/env python3
"""Paired test of two models on one regression task, with the scorer's own splits.

    python scripts/paired_test.py NKI age fs_aparc uncnn
    python scripts/paired_test.py NKI age fs_aparc uncnn --null-check 20

The benchmark keeps one score per fold and seed, not per person. This script rebuilds the
out-of-fold predictions of each model with eval/scorer.py (same seeds, splits and probe), and
checks its fold MAEs against cv_mae_values in each model's results.json. Each person is
validated in up to five seeds; their absolute errors are averaged first, so every person
counts once. The difference in MAE between the models then gets a bootstrap interval over
people and a paired sign-flip permutation test.

--null-check R runs the same test R times on two equally good models: the first model's
standardized features plus independent noise of the same size. The share of runs with
p < alpha estimates how often the test finds a difference that is not there.

Nothing in eval/scorer.py or the leaderboard changes. Only the feature and label tables are read.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eval"))
from scorer import SEEDS, TASK_TYPE, load_aligned, make_probe  # noqa: E402


def out_of_fold_errors(X, y, probe="linear", test_size=0.1):
    """Absolute error of every person in every seed where they are validated (NaN elsewhere),
    and the 25 fold MAEs in the order of run_regression."""
    errors = np.full((len(y), len(SEEDS)), np.nan)
    fold_mae = []
    for s, seed in enumerate(SEEDS):
        cv_idx, _ = train_test_split(np.arange(len(y)), test_size=int(test_size * len(y)), random_state=seed)
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for train_rel, val_rel in kf.split(cv_idx):
            train_idx, val_idx = cv_idx[train_rel], cv_idx[val_rel]
            pred = make_probe(probe, "regression", seed).fit(X[train_idx], y[train_idx]).predict(X[val_idx])
            errors[val_idx, s] = np.abs(y[val_idx] - pred)
            fold_mae.append(mean_absolute_error(y[val_idx], pred))
    return errors, fold_mae


def per_person(errors):
    """Mean absolute error of each person over the seeds that validated them."""
    seen = ~np.isnan(errors).all(axis=1)
    out = np.full(len(errors), np.nan)
    out[seen] = np.nanmean(errors[seen], axis=1)
    return out


def paired_stats(err_a, err_b, n_boot=10000, n_perm=10000, seed=0):
    """MAE(a) - MAE(b) over people, a percentile bootstrap 95% interval and a two-sided sign-flip p value."""
    keep = ~(np.isnan(err_a) | np.isnan(err_b))
    d = err_a[keep] - err_b[keep]
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (flips * d).mean(axis=1)
    p = (1 + int(np.sum(np.abs(null) >= abs(obs) - 1e-12))) / (1 + n_perm)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n_people": int(keep.sum()), "mae_diff": obs, "ci95": [float(lo), float(hi)], "p_value": float(p)}


def published_folds(model, dataset, task, probe):
    path = os.path.join(REPO, "models", model, "results.json")
    if not os.path.isfile(path):
        return None
    rows = [r for r in json.load(open(path)) if (r["dataset"], r["task"], r["probe"]) == (dataset, task, probe)]
    return rows[0]["cv_mae_values"] if rows else None


def features_path(model, dataset):
    for ext in (".csv", ".parquet"):
        p = os.path.join(REPO, "models", model, "features", dataset + ext)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"no features for {model} on {dataset}")


def subject_ids(path):
    cols = pd.read_csv(path, usecols=["subject_id"]) if path.endswith(".csv") else pd.read_parquet(path, columns=["subject_id"])
    return set(cols["subject_id"])


def null_check(X, y, probe, runs, noise, alpha, n_boot, n_perm):
    """Two equally good models: the same standardized features plus independent noise of equal size."""
    Z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    rng = np.random.default_rng(12345)
    ps = []
    for r in range(runs):
        a = per_person(out_of_fold_errors(Z + noise * rng.normal(size=Z.shape), y, probe)[0])
        b = per_person(out_of_fold_errors(Z + noise * rng.normal(size=Z.shape), y, probe)[0])
        ps.append(paired_stats(a, b, n_boot, n_perm, seed=r)["p_value"])
        print(f"  null run {r + 1}/{runs}: p = {ps[-1]:.4f}")
    return {"runs": runs, "noise_sd": noise, "alpha": alpha, "p_values": ps,
            "false_positive_rate": float(np.mean(np.array(ps) < alpha))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dataset")
    p.add_argument("task")
    p.add_argument("model_a", help="folder name under models/, e.g. fs_aparc")
    p.add_argument("model_b", help="folder name under models/, e.g. uncnn")
    p.add_argument("--probe", default="linear", choices=["linear", "rf"])
    p.add_argument("--labels", default=None, help="labels table, default labels/<dataset>.csv")
    p.add_argument("--features-a", default=None, help="features table of model_a, default models/<model_a>/features/<dataset>.*")
    p.add_argument("--features-b", default=None)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--null-check", type=int, default=0, metavar="R", help="runs of the equally-good-models check")
    p.add_argument("--noise", type=float, default=1.0, help="noise sd for --null-check, in units of feature sd")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--tol", type=float, default=1e-6, help="largest allowed gap to the published fold MAEs")
    p.add_argument("--out", default=None, help="write the result as JSON")
    args = p.parse_args(argv)

    if TASK_TYPE.get(args.task) != "regression":
        p.error(f"{args.task!r} is not a regression task; this script tests MAE only")
    labels = args.labels or os.path.join(REPO, "labels", f"{args.dataset}.csv")
    paths = [args.features_a or features_path(args.model_a, args.dataset),
             args.features_b or features_path(args.model_b, args.dataset)]
    if subject_ids(paths[0]) != subject_ids(paths[1]):
        print("FAILED: the two feature tables hold different people, so the splits would differ")
        return 1

    result = {"dataset": args.dataset, "task": args.task, "probe": args.probe,
              "model_a": args.model_a, "model_b": args.model_b, "fold_check": {}}
    errs, ys, ok = [], [], True
    for model, path in zip((args.model_a, args.model_b), paths):
        _, X, y, n, _ = load_aligned(path, labels, args.task, model)
        y = y.astype(float)
        print(f"{model}: {n} people, {X.shape[1]}-d features, {args.probe} probe")
        e, folds = out_of_fold_errors(X, y, args.probe)
        pub = published_folds(model, args.dataset, args.task, args.probe)
        gap = None if pub is None else float(np.max(np.abs(np.array(folds) - np.array(pub))))
        match = gap is not None and gap <= args.tol
        ok &= pub is None or match
        result["fold_check"][model] = {"cv_mae_mean": float(np.mean(folds)), "max_gap_to_published": gap,
                                       "matches": match if pub is not None else None}
        print(f"  cv MAE {np.mean(folds):.4f}; " + ("no published folds" if pub is None else
              f"largest gap to cv_mae_values {gap:.2e} ({'match' if match else 'MISMATCH'})"))
        errs.append(per_person(e))
        ys.append(y)
        if model == args.model_a:
            X_a = X
    if not np.array_equal(ys[0], ys[1]):
        print("FAILED: labels are not aligned between the two models")
        return 1

    stats = paired_stats(errs[0], errs[1], args.n_boot, args.n_perm)
    result.update(stats)
    print(f"\nMAE({args.model_a}) - MAE({args.model_b}) = {stats['mae_diff']:.3f} "
          f"[95% CI {stats['ci95'][0]:.3f}, {stats['ci95'][1]:.3f}], p = {stats['p_value']:.4f}, "
          f"{stats['n_people']} people (errors averaged over seeds first)")

    if args.null_check:
        print(f"\nnull check: two equally good copies of {args.model_a}, noise sd {args.noise}")
        result["null_check"] = null_check(X_a, ys[0], args.probe, args.null_check, args.noise, args.alpha,
                                          args.n_boot, args.n_perm)
        nc = result["null_check"]
        print(f"  p < {args.alpha} in {sum(v < args.alpha for v in nc['p_values'])} of {nc['runs']} runs "
              f"(false positive rate {nc['false_positive_rate']:.2f})")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    if not ok:
        print("\nFAILED: fold MAEs do not match the published cv_mae_values")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

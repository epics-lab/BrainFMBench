#!/usr/bin/env python3
"""Score the features of your own model on BrainFMBench, on a laptop.

  python score_my_model.py --demo          test the setup: rescore a published entry and compare every number
  python score_my_model.py my_features     score your model on sex and age, one dataset, linear probe
  python score_my_model.py my_features --datasets all --tasks all --probes all

my_features is a folder with one table per dataset, such as NKI.csv or HBN.parquet. The column subject_id holds
the person, every other column is one number of the embedding.

You compute the result yourself, so it is unofficial. It is not an entry of the leaderboard.
"""
import argparse
import contextlib
import csv
import datetime
import http.client
import importlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GITHUB = "https://github.com/epics-lab/BrainFMBench"
RAW = "https://raw.githubusercontent.com/epics-lab/BrainFMBench"
INSTALL = f"python -m pip install -r {RAW}/main/eval/requirements-scoring.txt"
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "brainfmbench"
UNOFFICIAL = "Unofficial result, computed by the user with score_my_model.py. Not an entry of the BrainFMBench leaderboard."
MIN_PEOPLE, MIN_GROUP = 50, 20   # with fewer, some folds of the protocol have nobody left to test on
LIMIT = 0.04   # what the demo may be off with the right packages, see check_demo
TIMES = """time on one core of a 2.1 GHz server, for the 958 people of NKI:
  features   linear sex   linear age   rf sex   rf age
  136        39 s         15 s         27 s     4 min
  768        2.3 min      1.3 min      1 min    22 min
All cores share the work, so we expect one to two minutes for the defaults on a laptop with four cores. More people or
features take longer, and the random forest is slow on age and every other regression."""

try:
    import numpy as np
    import pandas as pd
    for package in ("sklearn", "matplotlib", "yaml", "pyarrow"):
        importlib.import_module(package)
except ImportError as e:
    sys.exit(f"{e}. Install the packages first, with Python 3.11, 3.12 or 3.13:\n  {INSTALL}")


class DownloadError(Exception):
    """GitHub can't be reached or lacks a file."""


def get(url):
    """The bytes behind a link, or None if there is no such file."""
    try:
        with urllib.request.urlopen(url, timeout=60) as reply:
            return reply.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        hint = " Your network made too many downloads, wait a few minutes." if e.code == 429 else ""
        raise DownloadError(f"GitHub answered {e.code} {e.reason}.{hint}")
    except (OSError, http.client.HTTPException) as e:
        hint = " On a Mac with Python from python.org, run 'Install Certificates.command' once." if "CERTIFICATE" in str(e) else ""
        raise DownloadError(f"GitHub can't be reached: {e}.{hint}")


def find_benchmark():
    """(folder, commit, online): the checkout this file is in, or a cache folder for the newest commit on GitHub."""
    here = Path(__file__).resolve().parent.parent.parent
    if (here / "eval" / "scorer.py").is_file() and (here / "labels").is_dir():
        def git(*command):
            return subprocess.run(["git", "-C", str(here), *command], capture_output=True, text=True).stdout.split("\n")
        try:
            above, commit = git("rev-parse", "--show-prefix", "HEAD")[:2]
            changed = git("status", "--porcelain", "--untracked-files=no", "--", "eval", "labels", "scripts", "models")[0]
        except (OSError, ValueError):   # no git, or a copy without its history
            return here, "unknown", False
        return here, "unknown" if above else commit + " with local changes" * bool(changed), False
    try:
        newest = re.search(rb"([0-9a-f]{40}) refs/heads/main\n", get(f"{GITHUB}/info/refs?service=git-upload-pack") or b"")
        if not newest:
            raise DownloadError("GitHub gave no list of commits.")
        commit = newest[1].decode()
    except DownloadError as e:
        kept = sorted(CACHE.glob("*/eval/scorer.py"), key=os.path.getmtime)
        if not kept:
            raise
        commit = kept[-1].parent.parent.name
        print(f"Note: {e} Using the files of an earlier run.")
    return CACHE / commit, commit, True


def fetch(root, commit, paths, optional=False):
    """Download the files that are not in the cache yet, all from one commit."""
    def one(path):
        target = root / path
        if target.is_file():
            return
        data = get(f"{RAW}/{commit}/{path}")
        if data is None:
            if optional:
                return
            raise DownloadError(f"{path} is not in commit {commit[:7]}.")
        part = target.with_name(f"{target.name}.{os.getpid()}.part")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(data)
            part.replace(target)
        except OSError as e:
            raise DownloadError(f"The files can't be kept in {CACHE}: {e}. Set XDG_CACHE_HOME to a folder you can write to.")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, paths))


def load_code(root, commit, online):
    """The scorer and the ranking code of the benchmark itself, so scores and places follow its rules."""
    if online:
        fetch(root, commit, ["eval/scorer.py", "eval/requirements-scoring.txt", "scripts/make_leaderboard.py", "README.md"])
        # the README links the folder of every entry, in the preprocessing that the leaderboard shows
        entries = sorted(set(re.findall(r"/docs/models/([\w.-]+)/\)", (root / "README.md").read_text(encoding="utf-8"))))
        if "fs_aparc" not in entries:
            sys.exit(f"The README of commit {commit[:7]} no longer lists the entries. Please open an issue: {GITHUB}/issues")
        fetch(root, commit, [f"models/{m}/{f}" for m in entries for f in ("results.json", "model.yaml")], optional=True)
    sys.path[:0] = [str(root / "eval"), str(root / "scripts")]
    return importlib.import_module("scorer"), importlib.import_module("make_leaderboard")


def find_tables(folder, known):
    """{dataset: file} for the tables in a folder."""
    if not folder.is_dir():
        sys.exit(f"{folder} is a file. Give the folder that holds it." if folder.is_file() else
                 f"There is no folder {folder}. You are in {Path.cwd()}.")
    tables, ignored = {}, []
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".csv", ".parquet")):
        dataset = path.stem.upper()
        if dataset not in known:
            ignored.append(path.name)
        elif dataset in tables:
            sys.exit(f"{folder} has two tables for {dataset}: {tables[dataset].name} and {path.name}. Keep one.")
        else:
            tables[dataset] = path
    if ignored:
        print(f"Note: ignored, not named like a dataset: {', '.join(ignored[:5])}.")
    if not tables:
        sys.exit(f"{folder} has no table to score. Name each table like its dataset, for example NKI.csv. "
                 f"The datasets are {', '.join(known)}.")
    return tables


def almost_labels(values, labels):
    """(column number, label) for each feature column that alone is almost a label: it correlates above 0.99 or splits the two groups."""
    for task in labels:
        keep = labels[task].notna().to_numpy()
        y = labels[task].to_numpy(dtype=float)[keep]
        sizes = np.unique(y, return_counts=True)[1]
        if len(y) < MIN_PEOPLE or len(sizes) == 2 and sizes.min() < MIN_GROUP:
            continue   # not scored either, and a few people can look like that by chance
        y -= y.mean()
        for start in range(0, values.shape[1], 1000):   # a part at a time, copies of a wide table take a lot of memory
            with np.errstate(all="ignore"):   # a column with one value for everyone has no correlation
                X = values[keep, start:start + 1000]
                X -= X.mean(axis=0)
                hit = np.abs(y @ X) / np.linalg.norm(X, axis=0) / np.linalg.norm(y) > 0.99
            if len(sizes) == 2:
                low, high = X[y < 0], X[y > 0]
                hit |= (low.max(axis=0) < high.min(axis=0)) | (high.max(axis=0) < low.min(axis=0))
            yield from ((start + column, task) for column in np.flatnonzero(hit))


def read_features(path, dataset, labels, not_features, allow_labels=False):
    """The table with the subject IDs of the labels, ready for the scorer. Stops with every problem of the file in plain words."""
    try:
        table = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    except Exception as e:
        sys.exit(f"{path.name} can't be read as a table: {e}")
    if table.index.name == "subject_id":
        table = table.reset_index()
    if "subject_id" not in table:
        sys.exit(f"{path.name} has no column named subject_id. Its first row starts with {', '.join(map(str, table.columns[:3]))[:60]}. "
                 "The first row needs the column names, separated by commas, with subject_id for the people.")
    if table.empty:
        sys.exit(f"{path.name} has no rows.")

    plain = lambda v: re.sub(r"^sub-|\.0$", "", str(v).strip()).lstrip("0")
    known = {plain(i): i for i in labels["subject_id"]}
    given = list(table["subject_id"])
    ids = [known.get(plain(v)) for v in given]
    found = [i for i in ids if i is not None]
    if not found:
        sys.exit(f"No person in {path.name} is in {dataset}. Your IDs look like {given[0]}, the IDs of {dataset} look like {labels['subject_id'].iloc[0]}.")
    table = table[[i is not None for i in ids]].assign(subject_id=pd.Series(found, dtype=labels["subject_id"].dtype).to_numpy())
    features = table.drop(columns="subject_id")
    numbers = features.select_dtypes(["number", "bool"])
    values = numbers.to_numpy(dtype=float, na_value=np.nan)

    problems, notes = [], []
    twice = table["subject_id"][table["subject_id"].duplicated()].unique()
    if len(twice):
        problems.append(f"{len(twice)} people are in it more than once, for example {twice[0]}. Keep one row per person.")
    if not features.shape[1]:
        problems.append("It has no column next to subject_id.")
    wrong = [str(c) for c in features if str(c).lower() in {*not_features, "index"} or str(c).startswith("Unnamed")]
    if wrong:
        problems.append(f"Remove the column {', '.join(wrong[:5])}. Every column counts as a feature, so labels and row numbers don't belong here.")
    for c in features.columns.difference(numbers.columns, sort=False)[:3]:
        odd = features[c][pd.to_numeric(features[c], errors="coerce").isna()]
        problems.append(f"Column {c} holds text, for example {(odd if len(odd) else features[c]).iloc[0]!r}. Features have to be numbers.")
    bad = ~np.isfinite(values)
    if bad.any():
        r, c = np.argwhere(bad)[0]
        problems.append(f"{bad.sum()} values of {bad.any(axis=1).sum()} people are empty, NaN or infinite. "
                        f"The first is column {numbers.columns[c]} of {table['subject_id'].iloc[r]}.")
    same = (values == values[:1]).all(axis=0)
    if len(same) and same.all():
        problems.append("Everyone has the same numbers, so there is nothing to learn from. Check how the features were made.")
    elif same.any():
        notes.append(f"{same.sum()} of {len(same)} columns have one value for everyone and add nothing.")
    if not problems:
        tasks = [t for t in labels if t in not_features and t != "pair"]
        for column, task in list(almost_labels(values, labels.set_index("subject_id").loc[table["subject_id"], tasks]))[:5]:
            said = f"Column {numbers.columns[column]} alone is almost the label {task}. With a label in the features, the scores say nothing about the model."
            (notes if allow_labels else problems).append(said + " Remove it, or add --allow-label-columns if it is meant." * (not allow_labels))
    if problems:
        sys.exit(f"{path.name} can't be scored yet:\n" + "\n".join(f"  - {p}" for p in problems))

    renamed = [(v, i) for v, i in zip(given, ids) if i is not None and str(v) != str(i)]
    if renamed:
        notes.append(f"the IDs are written differently in the labels and were matched, {renamed[0][0]} is {renamed[0][1]}.")
    if len(found) < len(ids):
        notes.append(f"{len(ids) - len(found)} rows are left out, {dataset} has no labels for them, for example {given[ids.index(None)]}.")
    missing = sorted(set(labels["subject_id"]) - set(found))
    if missing:
        notes.append(f"{len(missing)} of {len(labels)} people are missing, for example {missing[0]}. "
                     "The leaderboard tests on everyone, so your scores get no place on it.")
    for n in notes:
        print(f"Note on {path.name}: {n}")
    return table


def score_table(scorer, table, labels_csv, dataset, tasks, probes, name):
    """Yields (row of results.json, people used, people missing, chance on these people) for each score, all from eval/scorer.py."""
    quiet = lambda: contextlib.redirect_stdout(io.StringIO())
    blocks = {str(c).split("_")[0] for c in table.columns.drop("subject_id")}
    folds = len(blocks) if blocks == {f"fold{k}" for k in range(len(blocks))} else 0
    if folds:
        print(f"Note on {dataset}: the columns come from {folds} fold encoders, so each gets its own probe and the scores are averaged.")
    with tempfile.TemporaryDirectory() as tmp:
        mine, everyone = os.path.join(tmp, "mine.parquet"), os.path.join(tmp, "everyone.parquet")
        table.to_parquet(mine, index=False)
        pd.read_csv(labels_csv)[["subject_id"]].assign(f0=0.0).to_parquet(everyone, index=False)
        for task in tasks:
            is_class = scorer.TASK_TYPE[task] == "classification"
            with quiet():
                try:
                    y, people = scorer.load_aligned(mine, labels_csv, task)[2:4]
                except ValueError:   # nobody has this label
                    y, people = [], 0
                missing = scorer.load_aligned(everyone, labels_csv, task)[3] - people
            groups = sorted(np.unique(y, return_counts=True)[1].tolist()) if is_class else []
            if people < MIN_PEOPLE or is_class and (len(groups) < 2 or groups[0] < MIN_GROUP):
                print(f"{dataset} {task}: skipped, too few people. You have {people}{f' in groups of {groups}' if groups else ''}. "
                      f"It takes {MIN_PEOPLE}, and {MIN_GROUP} in each group of a classification task.")
                continue
            chance = None
            if missing and not is_class:   # the published chance level is that of everyone, so score a feature that says nothing
                with quiet():
                    chance = scorer.run_regression({name: np.zeros((people, 1))}, y.astype(float), probe="linear")[name]["test_mae_mean"]
            for probe in probes:
                print(f"{dataset} {task}, {probe} probe: ", end="", flush=True)
                start = time.time()
                with quiet():
                    row = scorer.score_folds(mine, labels_csv, dataset, task, folds, name, probe) if folds else \
                        scorer.score(mine, labels_csv, dataset, task, name, probe)
                print(f"done in {time.time() - start:.0f} s", flush=True)
                yield row, people, missing, chance


def compare(L, scored, commit):
    """Chance, best FreeSurfer baseline and place of every score, by the code that ranks the site (scripts/make_leaderboard.py)."""
    board, summary = {}, []
    for r in L.load_rows() + [row for row, *_ in scored]:
        board.setdefault((r["probe"], r["model"], r["preprocessing"], r["dataset"]), {})[r["task"]] = r
    L._set_native(board)
    for row, people, missing, chance in scored:
        dataset, task, probe = row["dataset"], row["task"], row["probe"]
        key = "test_acc" if "test_acc_mean" in row else "test_mae"
        mine, std, metric, best = row[key + "_mean"], row[key + "_std"], L.METRIC[task, key], min if key == "test_mae" else max
        baseline = best(((cells[task][key + "_mean"], model) for (p, model, prep, ds), cells in board.items()
                         if (p, prep, ds) == (probe, "freesurfer", dataset) and task in cells and not missing), default=(None, None))
        entries, view = L.overview_data({k: v for k, v in board.items() if k[3] == dataset}, probe, "native") \
            if dataset in L.DATASETS else ([], [])
        column = next((c for c in view if c["task"] == task), None)
        place, why = None, ""
        if missing:
            why = f"no place, {missing} people are missing"
        elif column is None:
            why = "not on the leaderboard yet"
        elif column["small"]:
            why = f"not ranked, fewer than {L.MIN_RANKED} people in the smaller group"
        elif not column["sig"]:
            why = "not ranked, no entry is clearly above chance"
        else:
            place = 1 + int(np.sum(column["val"] < mine if key == "test_mae" else column["val"] > mine))
        chance = L._ov_chance(dataset, task, key) if chance is None else chance
        short = lambda v: "-" if v is None else f"{v:.{metric['places']}f}"
        summary.append(dict(
            model=row["model"], dataset=dataset, task=task, probe=probe, people=people, metric=metric["label"], score=mine, std=std,
            chance=chance, best_freesurfer=baseline[1], best_freesurfer_score=baseline[0], place=place,
            entries=int(np.sum(~np.isnan(column["val"]))) if place else None, not_ranked=why, commit=commit, note=UNOFFICIAL,
            _text=(L.fmt(mine, std, metric["places"]), short(chance), short(baseline[0]), f"{place} of {np.sum(~np.isnan(column['val']))}" if place else why),
            _strip=[(at, prep) for (_, prep), at in zip(entries, column["s"])] if place else []))
    return summary


def print_table(summary, commit):
    lines = [("dataset", "task", "probe", "score", "", "chance", "best FreeSurfer", "place")]
    for s in summary:
        score, chance, baseline, place = s["_text"]
        lines.append((s["dataset"], s["task"], s["probe"], score, s["metric"], chance, f"{baseline} {s['best_freesurfer'] or ''}", place))
    width = [max(map(len, column)) for column in zip(*lines)]
    print(f"\nUnofficial result, computed by you with benchmark commit {commit[:7] + commit[40:]}. Not an entry of the leaderboard.\n")
    for r in lines:
        print("  ".join(v.ljust(w) for v, w in zip(r, width)).rstrip())
    print("\nbal acc is balanced accuracy, higher is better. MAE is the mean absolute error, lower is better.")
    if any(s["place"] for s in summary):
        print("The place is among the entries of the skull stripped leaderboard and both FreeSurfer baselines, with yours added.\n"
              "It is only fair if your model saw skull stripped scans and was not trained or tuned on these people.")


def draw_card(summary, name, commit, path):
    """A picture to share: every score, where it lies between chance and the best entry, and the place."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    ink, soft, line, paper, deep, sun = "#1d2a24", "#5a6a62", "#dfe6e1", "#fbfbf9", "#1f4e3d", "#f2c14e"
    marks = {"unofficial": dict(marker="D", s=92, c=sun, edgecolors=deep, linewidths=1.6, zorder=4),
             "FreeSurfer": dict(marker="s", s=34, c=paper, edgecolors=ink, linewidths=1.1, zorder=3)}
    entry = dict(marker="o", s=52, c="#a9b8b0", edgecolors=paper, linewidths=1.1, zorder=2)
    rows = sorted(summary, key=lambda s: s["place"] is None)[:14]
    high, x0, x1 = 2.75 + 0.42 * len(rows), 5.8, 8.35
    fig = plt.figure(figsize=(10, high), facecolor=paper)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 10), ylim=(high, 0))
    ax.axis("off")
    write = lambda x, y, text, **k: ax.text(x, y, text, **{"color": ink, "fontsize": 11, "va": "center", "parse_math": False, **k})
    small = dict(color=soft, fontsize=9.5)
    ax.add_patch(Rectangle((0, 0), 10, 1.1, color=deep))
    write(0.4, 0.42, name if len(name) < 42 else name[:40] + "…", color="white", fontsize=19, weight="bold")
    write(0.4, 0.82, "Scored with BrainFMBench by the user, not an entry of the leaderboard", color="#dcebe4", fontsize=10.5)
    ax.add_patch(FancyBboxPatch((8.07, 0.29), 1.5, 0.3, boxstyle="round,pad=0.06", color=sun))
    write(8.82, 0.445, "UNOFFICIAL", color="#1f2a24", fontsize=11.5, weight="bold", ha="center")
    for x, head in ((0.4, "Dataset"), (1.4, "Task"), (3.0, "Probe"), (3.85, "Score"), (x0, "Chance"), (8.75, "Place")):
        write(x, 1.42, head, **small)
    write(x1, 1.42, "Best entry", ha="right", **small)
    for i, s in enumerate(rows):
        y = 1.86 + 0.42 * i
        ax.plot([0.4, 9.6], [y - 0.21] * 2, color=line, lw=0.8, zorder=0)
        for x, text in ((0.4, s["dataset"]), (1.4, s["task"]), (3.0, s["probe"]), (3.85, f"{s['_text'][0]} {s['metric']}")):
            write(x, y, text)
        if s["place"]:
            ax.plot([x0, x1], [y, y], color=line, lw=1.5, zorder=1)
            for at, prep in s["_strip"]:
                ax.scatter(x0 + at * (x1 - x0), y, **marks.get(prep, entry))
        write(8.75 if s["place"] else x0, y, s["_text"][3], **(dict(weight="bold") if s["place"] else small))
    for x, label, mark in ((0.5, "this model", marks["unofficial"]), (1.85, "leaderboard entry", entry), (3.8, "FreeSurfer baseline", marks["FreeSurfer"])):
        ax.scatter(x, high - 0.62, **mark)
        write(x + 0.16, high - 0.62, label, **small)
    if len(summary) > len(rows):
        write(9.6, high - 0.62, f"{len(summary) - len(rows)} more in scores.csv", ha="right", **small)
    write(0.4, high - 0.28, f"{datetime.date.today()}, skull stripped leaderboard at commit {commit[:7] + commit[40:]}. bal acc: higher is better. MAE: lower is better.", **small)
    fig.savefig(path, dpi=150, facecolor=paper, metadata={"Description": UNOFFICIAL})
    plt.close(fig)


def check_demo(rows, published, other=()):
    """Compare every stored number with the published results.json. True when the setup is fine. other: packages in another version.
    The right packages alone don't give the same digits everywhere. Two splits of a tree are often equally good, and then the last digit
    decides, which a Mac rounds in another way. In about 50 tries rounding alone moved a final score of this demo by up to 0.033."""
    flat = lambda v: v if isinstance(v, list) else [v]
    off, shifts, close, compared = set(), [], True, 0
    print("\nCompared with the published results.json:")
    for r in rows:
        where = f"{r['dataset']} {r['task']}, {r['probe']} probe"
        old = next((p for p in published if all(p[k] == r[k] for k in ("dataset", "task", "probe"))), None)
        if old is None:
            print(f"  {where}: not published yet")
            continue
        pairs = [(a, b) for k in r if k.startswith(("test_", "cv_")) for a, b in zip(flat(r[k]), flat(old[k]), strict=True)]
        gap, compared = max(abs(a - b) for a, b in pairs), compared + 1
        print(f"  {where}: {sum(a == b for a, b in pairs)} of {len(pairs)} numbers are identical to the last digit"
              + (f", the largest difference is {gap:.1g}" if gap else ""))
        if not all(abs(a - b) <= 1e-6 for a, b in pairs):   # less is rounding
            off.add((r["probe"], "test_acc_mean" in r))
        final = [k for k in r if k.startswith("test_") and k.endswith("_mean")]
        shifts += [abs(r[k] - old[k]) for k in final]
        close &= all(abs(r[k] - old[k]) <= LIMIT * max(1, abs(old[k])) for k in final)
    if not compared:
        return False
    if not off:
        print("Your setup gives the official numbers.")
        return True
    if close and (not other or off == {("linear", True)}):
        print(f"Your setup is fine. The final scores differ from the published ones by {max(shifts):.3f} at most. "
              "Small differences like these come from the processor, for example on a Mac.")
        return True
    print("This setup does not reproduce the leaderboard, so your own scores can be off too. "
          + (f"Install its package versions:\n  {INSTALL}" if other else f"The package versions are right, so please open an issue with this output: {GITHUB}/issues"))
    return False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, epilog=TIMES, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("features", nargs="?", type=Path, help="folder with one CSV or parquet table per dataset")
    p.add_argument("--datasets", nargs="+", metavar="NAME", help="default: NKI, or the first one you have. all: every one you have")
    p.add_argument("--tasks", nargs="+", metavar="NAME", help="default: sex age. all: every task the labels have")
    p.add_argument("--probes", nargs="+", metavar="NAME", help="default: linear. rf: the random forest. all: both")
    p.add_argument("--out", type=Path, help="folder for results.json, scores.csv and card.png. Default: brainfmbench_results/NAME")
    p.add_argument("--name", help="name of your model. Default: the name of the folder")
    p.add_argument("--allow-label-columns", action="store_true", help="score features in which one column alone is almost a label")
    p.add_argument("--demo", action="store_true", help="score the FreeSurfer features of CCNP and compare them with the published numbers")
    args = p.parse_args(argv)
    if args.demo == bool(args.features):
        p.error("give the folder with your features first, or --demo and no folder")

    root, commit, online = find_benchmark()
    scorer, L = load_code(root, commit, online)
    print(f"Benchmark commit {commit}, files in {root.parent if online else root}".replace(f" {Path.home()}{os.sep}", f" ~{os.sep}"))
    pins = re.findall(r"^(scikit-learn|numpy|pandas)==(\S+)", (root / "eval" / "requirements-scoring.txt").read_text(), re.M)
    other = [f"{k} {importlib.metadata.version(k)} instead of {v}" for k, v in pins if importlib.metadata.version(k) != v]
    if other:
        print(f"Note: you have {', '.join(other)}, so your scores can differ a little from official ones. The right versions:\n  {INSTALL}")

    def pick(given, default, allowed, what):
        words = [w.lower() for g in given or default for w in g.split(",") if w]
        wrong = [w for w in words if w not in ["all", *(a.lower() for a in allowed)]]
        if wrong:
            sys.exit(f"{wrong[0]} is not a {what} to choose from here. Take {', '.join(allowed)} or all.")
        return [a for a in allowed if a.lower() in words or "all" in words]

    known = [*L.DATASETS, *L.NEXT_DATASETS]
    if args.demo:
        name, first = args.name or "FS aparc", "CCNP"
        tables = {d: root / "models" / "fs_aparc" / "features" / f"{d}.csv" for d in L.DATASETS}
        if not online and not tables[first].is_file():
            sys.exit(f"The demo needs {tables[first]}, which is not in this clone.")
    else:
        folder = args.features.resolve()
        name = args.name or (folder.parent if folder.name == "features" else folder).name
        tables = find_tables(args.features, known)
        first = next(d for d in ["NKI", *known] if d in tables)
        if not args.datasets and len(tables) > 1:
            print(f"Scoring {first} only, to keep the first run short. For {', '.join(d for d in tables if d != first)} too, add --datasets all.")
    datasets = pick(args.datasets, [first], [d for d in known if d in tables], "dataset")
    tasks = pick(args.tasks, ["sex"] if args.demo else ["sex", "age"], list(scorer.TASK_TYPE), "task")
    probes = pick(args.probes, ["all"] if args.demo else ["linear"], list(scorer.PROBES), "probe")
    out = args.out or Path("brainfmbench_results") / (re.sub(r"[^\w.-]+", "_", name).strip("._") or "model")
    if root / "models" in [out.resolve(), *out.resolve().parents]:
        sys.exit("Choose another --out. The folder models holds the official results.")
    first, number = out if out.name else out.resolve(), 1
    while any((out / f).exists() for f in ("results.json", "scores.csv", "card.png")):   # an earlier result stays as it is
        number += 1
        out = first.with_name(f"{first.name}_{number}")
    if online:
        fetch(root, commit, [f"labels/{d}.csv" for d in datasets])
        fetch(root, commit, [f"models/fs_aparc/features/{d}.csv" for d in datasets], optional=True)   # for the chance level and the demo

    ready = []
    for d in datasets:
        labels = pd.read_csv(root / "labels" / f"{d}.csv")
        ready.append((d, read_features(tables[d], d, labels, {*scorer.TASK_TYPE, "gender", "pair"}, args.allow_label_columns), [t for t in tasks if t in labels]))
        if args.tasks and "all" not in args.tasks and len(ready[-1][2]) < len(tasks):
            print(f"Note: {d} has no label for {', '.join(t for t in tasks if t not in labels)}.")
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.exit(f"The results can't be written to {out}, choose another --out: {e}")
    scored, rows = [], []
    for d, table, here in ready:
        for row, *rest in score_table(scorer, table, str(root / "labels" / f"{d}.csv"), d, here, probes, name):
            rows.append(dict(row, preprocessing="unofficial", commit=commit, note=UNOFFICIAL))
            scored.append((rows[-1], *rest))
            (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")   # keeps what is done if you stop
    if not rows:
        sys.exit("Nothing was scored.")
    summary = compare(L, scored, commit)

    print_table(summary, commit)
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, [k for k in summary[0] if k[0] != "_"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)
    draw_card(summary, name, commit, out / "card.png")
    print(f"\nWritten to {out}: results.json, scores.csv and card.png." + f" Your earlier result is still in {first}." * (number > 1))
    if args.demo:
        return 0 if check_demo(rows, json.loads((root / "models" / "fs_aparc" / "results.json").read_text(encoding="utf-8")), other) else 1
    print("To get on the leaderboard, open a pull request: https://www.epics-lab.ca/BrainFMBench/docs/submit/")
    return 0


if __name__ == "__main__":
    if os.name == "nt" and not sys.flags.utf8_mode:   # the benchmark's own code opens UTF-8 files without naming the encoding
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    sys.stdout.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except DownloadError as e:
        sys.exit(f"{e}\nThe tool needs about 4 MB from GitHub once: the scorer, the labels and the published results. "
                 "Run it again, it goes on where it stopped. Without a network, run it inside a clone of the repository.")
    except KeyboardInterrupt:
        sys.exit("\nStopped.")

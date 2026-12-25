"""tools/score_my_model: the scorer's own numbers, the places of the site, plain words for bad tables, and no network needed."""
import csv
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, "tools", "score_my_model", "score_my_model.py")
sys.path.insert(0, os.path.dirname(TOOL))
import score_my_model as tool  # noqa: E402

ROOT, COMMIT, ONLINE = tool.find_benchmark()
scorer, L = tool.load_code(ROOT, COMMIT, ONLINE)
import build_docs  # noqa: E402
LABELS = {d: pd.read_csv(ROOT / "labels" / f"{d}.csv") for d in ("CCNP", "PNC")}
NOT_FEATURES = {*scorer.TASK_TYPE, "gender", "pair"}
PUBLISHED, LINEAR = (next(r for r in json.loads((ROOT / "models" / "fs_aparc" / "results.json").read_text())
                          if (r["dataset"], r["task"], r["probe"]) == ("CCNP", "sex", probe)) for probe in ("rf", "linear"))


def _features(dataset="CCNP", d=3):
    X = np.random.default_rng(0).normal(size=(len(LABELS[dataset]), d))
    return pd.DataFrame(X).add_prefix("f").assign(subject_id=LABELS[dataset]["subject_id"])


def _read(tmp_path, table, dataset="CCNP"):
    path = tmp_path / f"{dataset}.csv"
    table.to_csv(path, index=False)
    return tool.read_features(path, dataset, LABELS[dataset], NOT_FEATURES)


@pytest.fixture
def quick(monkeypatch):
    """One seed and two grid points. The splits and the code stay those of the scorer."""
    monkeypatch.setattr(scorer, "SEEDS", [0])
    monkeypatch.setattr(scorer, "C_GRID", np.array([0.01, 1.0]))
    monkeypatch.setattr(scorer, "ALPHA_GRID", np.array([1.0, 100.0]))


def test_places_are_the_ranks_of_the_docs():
    """Published entries, handed in as if they were new, get the rank that their docs page shows."""
    rows = [r for r in L.load_rows() if r["dataset"] in L.DATASETS]
    native = build_docs.build_tables(rows)[0]
    checked = 0
    for model in ("FS aparc", "FS Schaefer", "un-CNN", "AnatCL (Local)"):
        own = [r for r in rows if r["model"] == model and L._in_view(model, r["preprocessing"], "native")]
        for s in tool.compare(L, [(dict(r, model="mine", preprocessing="unofficial"), 1, 0, None) for r in own], COMMIT):
            order, d, ranked = build_docs.ranked(native, s["probe"], s["dataset"], s["task"])
            assert bool(s["place"]) == ranked and bool(s["not_ranked"]) != ranked
            if ranked:
                value = d[model][0]
                assert s["place"] == 1 + sum(d[m][0] < value if s["metric"] == "MAE" else d[m][0] > value for m in order)
                assert s["entries"] == len(order) + 1
                checked += 1
    assert checked > 50


def test_run_writes_the_scorers_numbers_and_says_unofficial(tmp_path, quick, capsys):
    folder = tmp_path / "my model"
    folder.mkdir()
    table = _features()
    table["f0"] += LABELS["CCNP"]["sex"].fillna(0)
    table.to_csv(folder / "ccnp.csv", index=False)
    assert tool.main([str(folder), "--out", str(tmp_path / "out")]) == 0
    rows = json.load(open(tmp_path / "out" / "results.json"))
    assert [(r["dataset"], r["task"], r["probe"]) for r in rows] == [("CCNP", "sex", "linear"), ("CCNP", "age", "linear")]
    for r in rows:
        assert r.pop("preprocessing") == "unofficial" and "Not an entry" in r.pop("note") and r.pop("commit") == COMMIT
        fresh = scorer.score(str(folder / "ccnp.csv"), str(ROOT / "labels" / "CCNP.csv"), "CCNP", r["task"], "my model", r["probe"])
        for k in fresh:
            assert r[k] == (pytest.approx(fresh[k], abs=1e-12) if k.startswith(("test_", "cv_")) and r["task"] == "age" else fresh[k])
    summary = list(csv.DictReader(open(tmp_path / "out" / "scores.csv")))
    assert len(summary) == 2 and all("Not an entry" in s["note"] and s["place"] for s in summary)
    assert b"Not an entry" in (tmp_path / "out" / "card.png").read_bytes()
    assert "Not an entry of the leaderboard" in capsys.readouterr().out


def test_half_of_the_people_get_a_score_and_their_own_chance_but_no_place(tmp_path, quick, capsys):
    half = _features().iloc[::2]
    half.to_csv(tmp_path / "CCNP.csv", index=False)
    assert tool.main([str(tmp_path), "--tasks", "age", "--out", str(tmp_path / "out")]) == 0
    s = next(csv.DictReader(open(tmp_path / "out" / "scores.csv")))
    assert s["place"] == s["best_freesurfer"] == "" and re.search(r"no place, \d+ people are missing", s["not_ranked"])
    age = LABELS["CCNP"].iloc[::2]["age"].dropna().to_numpy()
    rest, test = train_test_split(np.arange(len(age)), test_size=int(0.1 * len(age)), random_state=0)
    assert float(s["chance"]) == pytest.approx(np.abs(age[test] - age[rest].mean()).mean())


@pytest.mark.skipif(not (ROOT / "models" / "fs_aparc" / "features" / "CCNP.csv").is_file(), reason="sparse checkout")
@pytest.mark.skipif(any(importlib.metadata.version(k) != v for k, v in re.findall(
    r"^(scikit-learn|numpy)==(\S+)", (ROOT / "eval" / "requirements-scoring.txt").read_text(), re.M)), reason="other package versions")
@pytest.mark.skipif(platform.machine().lower() not in ("x86_64", "amd64"), reason="another processor decides between equally good splits in another way")
def test_scores_are_the_published_ones_to_the_last_digit(monkeypatch):
    """The first of the five seeds, to keep it short. `score_my_model.py --demo` compares all five."""
    monkeypatch.setattr(scorer, "SEEDS", scorer.SEEDS[:1])
    table = tool.read_features(ROOT / "models" / "fs_aparc" / "features" / "CCNP.csv", "CCNP", LABELS["CCNP"], NOT_FEATURES)
    (row, people, missing, _), = tool.score_table(scorer, table, str(ROOT / "labels" / "CCNP.csv"), "CCNP", ["sex"], ["rf"], "x")
    for k in ("test_acc_seeds", "test_auc_seeds", "cv_acc_values", "cv_auc_values"):
        assert row[k] == PUBLISHED[k][:len(row[k])]
    assert (people, missing) == (177, 0)


def test_demo_passes_on_another_processor_but_not_with_other_packages(capsys):
    published = [PUBLISHED, LINEAR]
    assert tool.check_demo(published, published)
    assert "64 of 64 numbers are identical" in capsys.readouterr().out
    assert tool.check_demo([dict(PUBLISHED, test_acc_mean=PUBLISHED["test_acc_mean"] + 1e-15)], published)      # rounding
    mac = [dict(PUBLISHED, test_auc_mean=PUBLISHED["test_auc_mean"] + 0.004, cv_acc_values=[PUBLISHED["cv_acc_values"][0] - 0.04, *PUBLISHED["cv_acc_values"][1:]]), LINEAR]
    assert tool.check_demo(mac, published) and "differ from the published ones by 0.004 at most" in capsys.readouterr().out
    assert not tool.check_demo(mac, published, ["scikit-learn 1.9.1 instead of 1.7.1"]) and "Install its package versions" in capsys.readouterr().out
    assert not tool.check_demo([dict(PUBLISHED, test_acc_mean=0.6)], published) and "open an issue" in capsys.readouterr().out
    assert not tool.check_demo([dict(PUBLISHED, dataset="PAN")], published)                                     # nothing to compare


@pytest.mark.parametrize("shift, code, message", [
    (0, 0, "Your setup gives the official numbers"), (1e-7, 0, "Your setup gives the official numbers"),
    (1e-3, 0, "Your setup is fine"), (0.05, 1, "does not reproduce the leaderboard"), (float("nan"), 1, "does not reproduce the leaderboard")])
def test_demo_forgives_the_linear_probe_only_a_little(tmp_path, monkeypatch, capsys, shift, code, message):
    moved = dict(LINEAR, test_acc_mean=LINEAR["test_acc_mean"] + shift)
    monkeypatch.setattr(tool, "score_table", lambda *a: iter([(moved, 177, 0, None)]))
    assert tool.main(["--demo", "--probes", "linear", "--out", str(tmp_path / "out")]) == code
    assert message in capsys.readouterr().out


def test_a_label_under_another_name_stops_the_run_unless_it_is_meant(tmp_path, quick, capsys):
    age, sex = (LABELS["CCNP"][t].fillna(9) for t in ("age", "sex"))   # one person has neither
    rng = np.random.default_rng(1)
    fine = _features().assign(guess=age + rng.normal(size=len(age)), flat=0.1)   # a good guess of the age is not a copy of it
    assert len(_read(tmp_path, fine)) == len(age)
    for name, column, label in (("age_years", age, "age"), ("months", (-12 * age).round(), "age"), ("group", sex + rng.uniform(1, 1.9, len(sex)), "sex")):
        with pytest.raises(SystemExit, match=f"Column {name} alone is almost the label {label}.*--allow-label-columns"):
            _read(tmp_path, fine.assign(**{name: column}))
    run = [str(tmp_path), "--tasks", "age", "--out", str(tmp_path / "out")]   # with the last of the three tables
    with pytest.raises(SystemExit, match="Column group"):
        tool.main(run)
    assert tool.main([*run, "--allow-label-columns"]) == 0 and "Column group alone is almost the label sex" in capsys.readouterr().out


def test_a_second_run_keeps_the_first_result(tmp_path, quick, capsys):
    _features().to_csv(tmp_path / "CCNP.csv", index=False)
    run = [str(tmp_path), "--tasks", "age", "--out", str(tmp_path / "out")]
    assert tool.main(run) == 0
    first = {f.name: f.read_bytes() for f in (tmp_path / "out").iterdir()}
    assert tool.main([*run, "--name", "second"]) == 0 and "Your earlier result is still in" in capsys.readouterr().out
    assert tool.main([*run, "--name", "third"]) == 0
    assert len(first) == 3 and first == {f.name: f.read_bytes() for f in (tmp_path / "out").iterdir()}
    assert [json.load(open(tmp_path / f"out_{k}" / "results.json"))[0]["model"] for k in (2, 3)] == ["second", "third"]


@pytest.mark.parametrize("change, message", [
    (lambda t: t.rename(columns={"subject_id": "participant_id"}), "no column named subject_id"),
    (lambda t: t.assign(subject_id=[f"x{i}" for i in range(len(t))]), "No person in CCNP.csv is in CCNP"),
    (lambda t: pd.concat([t, t[:2]]), "2 people are in it more than once"),
    (lambda t: t.assign(f1=t.f1.where(t.f1 > 0)), "are empty, NaN or infinite"),
    (lambda t: t.assign(f1=np.inf), "are empty, NaN or infinite"),
    (lambda t: t.assign(site="Beijing"), "Column site holds text, for example 'Beijing'"),
    (lambda t: t.assign(Age=1.0), "Remove the column Age"),
    (lambda t: t.reset_index(names="Unnamed: 0"), "Remove the column Unnamed: 0"),
    (lambda t: t.reset_index(), "Remove the column index"),
    (lambda t: t.assign(f0=1, f1=2, f2=3), "Everyone has the same numbers"),
    (lambda t: t[["subject_id"]], "no column next to subject_id"),
    (lambda t: t[:0], "has no rows"),
])
def test_a_bad_table_is_explained(tmp_path, change, message):
    with pytest.raises(SystemExit, match=re.escape(message)):
        _read(tmp_path, change(_features()))


@pytest.mark.parametrize("dataset, write", [
    ("CCNP", lambda i: f"sub-{i}"), ("PNC", lambda i: f"sub-{i}"), ("PNC", str), ("PNC", lambda i: f"00{i}"), ("PNC", float)])
def test_ids_are_matched_in_every_spelling(tmp_path, dataset, write, capsys):
    table = _features(dataset)
    given = table.assign(subject_id=[write(i) for i in table["subject_id"]])
    given.to_parquet(tmp_path / f"{dataset}.parquet")
    read = tool.read_features(tmp_path / f"{dataset}.parquet", dataset, LABELS[dataset], NOT_FEATURES)
    assert read["subject_id"].dtype == LABELS[dataset]["subject_id"].dtype
    assert read["subject_id"].tolist() == LABELS[dataset]["subject_id"].tolist()


def test_missing_and_extra_people_are_named(tmp_path, capsys):
    table = _features()
    _read(tmp_path, pd.concat([table[5:], table[:1].assign(subject_id="nobody")]).assign(f2=0))
    said = capsys.readouterr().out
    assert "5 of 178 people are missing" in said and "1 rows are left out" in said and "1 of 3 columns have one value" in said


def test_folder_problems(tmp_path):
    for files, message in (([], "has no table to score"), (["NKI_v2.csv"], "has no table to score"), (["NKI.csv", "nki.parquet"], "two tables for NKI")):
        shutil.rmtree(tmp_path / "in", ignore_errors=True)
        (tmp_path / "in").mkdir()
        for f in files:
            (tmp_path / "in" / f).touch()
        with pytest.raises(SystemExit, match=message):
            tool.find_tables(tmp_path / "in", ["NKI"])
    with pytest.raises(SystemExit, match="There is no folder"):
        tool.find_tables(tmp_path / "nowhere", ["NKI"])


def test_results_never_go_next_to_the_official_ones(tmp_path):
    _features().to_csv(tmp_path / "CCNP.csv", index=False)
    with pytest.raises(SystemExit, match="official results"):
        tool.main([str(tmp_path), "--out", str(ROOT / "models" / "mine")])


def test_download_takes_one_commit_and_ranks_like_a_checkout(tmp_path, monkeypatch):
    """The GitHub path with this checkout in place of GitHub."""
    commit, asked = "c" * 40, []

    def get(url):
        if "/info/refs" in url:
            return f"003d{commit} refs/heads/main\n".encode()
        assert url.startswith(f"{tool.RAW}/{commit}/")
        asked.append(url.split(commit + "/")[1])
        path = ROOT / asked[-1]
        return path.read_bytes() if path.is_file() else None

    monkeypatch.setattr(tool, "get", get)
    monkeypatch.setattr(tool, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(tool, "__file__", str(tmp_path / "score_my_model.py"))
    root, found, online = tool.find_benchmark()
    assert (root, found, online) == (tmp_path / "cache" / commit, commit, True)
    tool.load_code(root, commit, online)
    tool.fetch(root, commit, ["labels/CCNP.csv"])
    tool.fetch(root, commit, ["models/nobody/features/CCNP.csv"], optional=True)
    with pytest.raises(tool.DownloadError):
        tool.fetch(root, commit, ["labels/NOPE.csv"])
    assert len(asked) == len(set(asked)) and sum((root / a).stat().st_size for a in asked if (root / a).is_file()) < 5e6

    own = [r for r in L.load_rows() if r["model"] == "FS aparc" and r["dataset"] == "CCNP"]
    scored = [(dict(r, model="mine", preprocessing="unofficial"), 1, 0, None) for r in own]
    here = [(s["place"], s["entries"], s["best_freesurfer"]) for s in tool.compare(L, scored, COMMIT)]
    monkeypatch.setattr(L, "REPO", str(root))
    assert here == [(s["place"], s["entries"], s["best_freesurfer"]) for s in tool.compare(L, scored, COMMIT)]


def test_without_a_network_it_says_what_to_do(tmp_path):
    shutil.copy(TOOL, tmp_path)
    env = {**os.environ, "XDG_CACHE_HOME": str(tmp_path), "HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9"}
    r = subprocess.run([sys.executable, str(tmp_path / "score_my_model.py"), "--demo"], env=env, cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 1 and "GitHub can't be reached" in r.stderr and "clone of the repository" in r.stderr and "Traceback" not in r.stderr

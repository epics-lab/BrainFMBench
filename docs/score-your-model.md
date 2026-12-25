# Score your model yourself

See where a model would stand before you submit it. `score_my_model.py` takes a table with your features, runs the scoring code of the benchmark on your laptop and compares the result with the entries of the skull stripped leaderboard. It needs no clone of the repository, and no scans once you have the features.

!!! note "Unofficial"
    You compute this result yourself. It is not an entry of the leaderboard, and the table, the picture and the files say so. For an official entry, [submit your model](submit/index.md).

## Start

```bash
curl -O https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/tools/score_my_model/score_my_model.py
python -m pip install -r https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/eval/requirements-scoring.txt
python score_my_model.py --demo
python score_my_model.py my_features
```

`--demo` scores the FreeSurfer features of CCNP again and compares every number with the published ones. Run it first, it tells you if your setup reproduces the leaderboard. On a Mac the random forest can come out a little different, because its processor rounds in another way. The demo knows that and tells you how much. Use Python 3.11, 3.12 or 3.13, so that you get the exact package versions of the leaderboard.

There is also a [notebook](https://github.com/epics-lab/BrainFMBench/blob/main/tools/score_my_model/score_my_model.ipynb), on your computer or [on Colab](https://colab.research.google.com/github/epics-lab/BrainFMBench/blob/main/tools/score_my_model/score_my_model.ipynb), and a page with [three project ideas for a hackathon](https://github.com/epics-lab/BrainFMBench/blob/main/tools/score_my_model/BRAINHACK.md).

## Your features

A folder with one CSV or parquet table per dataset, named like the dataset. One dataset is enough.

```text title="my_features/NKI.csv"
subject_id,f0,f1,f2,f3
A000XXXXX,0.12,-1.03,0.48,2.10
A000YYYYY,0.31,-0.87,0.52,1.94
```

- One row per person, for everyone in the [label file](https://github.com/epics-lab/BrainFMBench/tree/main/labels) of the dataset. IDs work with and without `sub-`.
- Every other column is one number of the embedding. Labels such as age don't belong in the table. If one column alone is almost a label, the tool stops and names it.
- The scans of the five [datasets](datasets/index.md) on the leaderboard are shared openly by Reproducible Brain Charts. Give your model [skull stripped](protocol.md#two-leaderboards) scans.

The tool checks the table first and says in plain words what to fix.

## Options

| Option | Default | Other choices |
|---|---|---|
| `--datasets` | NKI, or the first one you have | names, or `all` you have |
| `--tasks` | `sex age` | names from [Tasks](tasks.md), or `all` |
| `--probes` | `linear` | `rf`, the random forest, or `all` for both |
| `--name` | the name of the folder | the name on the picture |
| `--out` | `brainfmbench_results/NAME` | another folder |
| `--allow-label-columns` | off | on, if a column that is almost a label is meant |

## Time

Measured on one core of a 2.1 GHz server, for the 958 people of NKI:

| Features | Linear, sex | Linear, age | Random forest, sex | Random forest, age |
|---|---|---|---|---|
| 136 | 39 s | 15 s | 27 s | 4 min |
| 768 | 2.3 min | 1.3 min | 1 min | 22 min |

All cores share the work. The defaults, sex and age with the linear probe, add up to 3.6 minutes for 768 features. On a laptop with four cores we expect one to two minutes. More people or features take longer.

## What you get

A table on the screen, and three files: `results.json` in the format of the repository, `scores.csv` with one line per score, and `card.png`, a picture to share. A second run doesn't replace them, it writes to a new folder with a number. Each score comes with the chance level, the better of the two FreeSurfer baselines and the place your model would have on the [skull stripped leaderboard](protocol.md#two-leaderboards).

The place follows the [ranking of the leaderboard](protocol.md#ranking), computed by the same code. Sometimes there is no place, and the tool says why:

- no entry is clearly above chance on this task, or its smaller group has fewer than 80 people
- people are missing in your table, so your model was tested on other people than the entries. The chance level is then that of your people
- the dataset is not on the leaderboard yet

## What the place can't tell you

- **Seen before.** If your model was trained or tuned on people of these datasets, its scores are too good.
- **Picked as the best.** If you score many versions and keep the best one, its score is too good as well.
- **Small gaps.** Most neighbors on the leaderboard are closer to each other than the spread over the five seeds, the number after ±.
- **Input.** The place counts only for skull stripped input. The tool can't see what your model saw.

## Where the files come from

The scorer, the labels and the published results come from one commit on GitHub, about 4 MB for one dataset, and are kept in `.cache/brainfmbench` in your home folder. The tool prints the commit and writes it into the files. Inside a clone of the repository it uses the files that are there. The labels have the [terms of each dataset](https://github.com/epics-lab/BrainFMBench/blob/main/labels/README.md).

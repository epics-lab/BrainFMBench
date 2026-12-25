# Score your own model

See where a model would stand on the [BrainFMBench leaderboard](https://www.epics-lab.ca/BrainFMBench/) before you submit it.
The tool takes a table with your features, runs the scoring code of the benchmark on your laptop and compares the result with the
entries of the skull stripped leaderboard. It needs no clone of this repository, and no scans once you have the features.

The result is unofficial. You compute it yourself, and it is not an entry of the leaderboard.

## Start

```bash
curl -O https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/tools/score_my_model/score_my_model.py
python -m pip install -r https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/eval/requirements-scoring.txt
python score_my_model.py --demo
python score_my_model.py my_features
```

`--demo` scores the FreeSurfer features of CCNP again and compares every number with the published ones. Run it first. It takes
less than a minute, tells you if your setup reproduces the leaderboard, and shows what the result looks like. On a Mac the random
forest can come out a little different, because its processor rounds in another way. The demo knows that and tells you how much.

`my_features` is a folder with one table per dataset, for example `NKI.csv`: the column `subject_id`, then one column per number of
the embedding. This is the format of `models/<name>/features` in this repository.

The exact package versions of the leaderboard need Python 3.11, 3.12 or 3.13. On 3.10 or 3.14 install `scikit-learn pandas matplotlib
pyarrow pyyaml` instead. The tool then says that your scores can differ a little from official ones.

## More

- [Docs page](https://www.epics-lab.ca/BrainFMBench/docs/score-your-model/): the format, the options, the time it takes, and what the place means
- [Notebook](score_my_model.ipynb): the same step by step, on your computer or
  [on Colab](https://colab.research.google.com/github/epics-lab/BrainFMBench/blob/main/tools/score_my_model/score_my_model.ipynb)
- [Projects](https://www.epics-lab.ca/BrainFMBench/docs/projects/): three ideas for what to do with it, and everything else that is open
- [Submit a model](https://www.epics-lab.ca/BrainFMBench/docs/submit/), for an official entry

# Projects

Work around BrainFMBench that anyone can join. To join a project, write one line in its issue or ask on [Discord](https://discord.gg/zgMEYc7bKa). You don't have to know the whole benchmark first.

## Open projects

| Project | What it is about | Start here |
|---|---|---|
| **Models and FreeSurfer together** | What do the models see that FreeSurfer does not? If both together predict better than each alone, they hold different things. | [On&nbsp;a&nbsp;laptop](#models-and-freesurfer-together) |
| **How few numbers are enough?** | A model gives hundreds of numbers per scan. How many of them do age and sex really need? | [On&nbsp;a&nbsp;laptop](#how-few-numbers-are-enough) |
| **Who does it work for?** | One score hides differences between people. Compare young and old, or other groups. | [On&nbsp;a&nbsp;laptop](#who-does-it-work-for) |
| **Quality control task** | Can the features of a model tell a good scan from a bad one? Expert ratings exist for HBN. | [Issue 90](https://github.com/epics-lab/BrainFMBench/issues/90) |

## Running projects

| Project | What it is about | Where |
|---|---|---|
| **Normalization sensitivity** | How much do the scores change when the intensities of a scan are normalized in another way? | [Issue 131](https://github.com/epics-lab/BrainFMBench/issues/131) |
| **Scanner effects** | Can you tell from the features which scanner a scan comes from? | [Issue 134](https://github.com/epics-lab/BrainFMBench/issues/134) |
| **New datasets** | More open cohorts, above all with older adults and dementia. | [Issue 83](https://github.com/epics-lab/BrainFMBench/issues/83) |
| **Your own data** | Run the models on scans that have to stay where they are. | [Issue 127](https://github.com/epics-lab/BrainFMBench/issues/127) |
| **Nipoppy** | Start the preprocessing and the feature extraction from Nipoppy. | [Issue 127](https://github.com/epics-lab/BrainFMBench/issues/127) |
| **LLM track** | How do general AI models do on the same tasks? | [Issue 103](https://github.com/epics-lab/BrainFMBench/issues/103) |
| **DINOv3 baselines** | Models that learned from everyday pictures, as a comparison to brain models. | [Issue 126](https://github.com/epics-lab/BrainFMBench/issues/126) |
| **Attentive probing** | Does it help to learn which parts of a scan matter, instead of taking the mean? | [First&nbsp;results](experimental.md) |
| **VoxelQC** | A viewer for the scans before and after preprocessing. | [The tool](voxelqc.md) |
| **Feature storage** | A better home for the large feature files than this repository. | [Issue 114](https://github.com/epics-lab/BrainFMBench/issues/114) |

## Start on a laptop

These three need only the tool [Score your own model](score-your-model.md) and the public features of the leaderboard. Every entry has its tables in [`models/<name>/features`](https://github.com/epics-lab/BrainFMBench/tree/main/models), the FreeSurfer baselines too. No scans, no GPU. First run `python score_my_model.py --demo`, then the first step of your project. Each first step took less than nine minutes on a single core.

One rule for all three: decide what you compare before you look at the scores. If you try fifty versions and keep the best, its score is too good.

### Models and FreeSurfer together

**Goal.** Put the features of a model next to the FreeSurfer features. If both together do better than each alone, they hold different things.

**First step.** Score both together, and look up each alone on the [leaderboard](https://www.epics-lab.ca/BrainFMBench/).

```python
import os
import pandas as pd

MODELS = "https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/models"
freesurfer = pd.read_csv(f"{MODELS}/fs_aparc/features/NKI.csv")
model = pd.read_csv(f"{MODELS}/dinov3d-neuro/features/NKI.csv")   # or another folder of models/, a few tables are .parquet
os.makedirs("both", exist_ok=True)
freesurfer.merge(model, on="subject_id", suffixes=("_fs", "")).to_csv("both/NKI.csv", index=False)
```

```bash
python score_my_model.py both
```

**Finished.** One figure for sex, age and BMI on at least two datasets, with three points per model: FreeSurfer, the model, both. Two sentences on where the sum is better than its parts.

### How few numbers are enough?

**Goal.** An embedding has hundreds of numbers. Find out how many of them age and sex really need.

**First step.** Keep 8, 32 and 128 random columns of one model.

```python
import os
import pandas as pd

MODELS = "https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/models"
full = pd.read_csv(f"{MODELS}/dinov3d-neuro/features/NKI.csv").set_index("subject_id")   # or another folder of models/, a few tables are .parquet
for k in (8, 32, 128):
    os.makedirs(f"random_{k}", exist_ok=True)
    full.sample(n=k, axis=1, random_state=0).to_csv(f"random_{k}/NKI.csv")
```

```bash
python score_my_model.py random_8
python score_my_model.py random_32
python score_my_model.py random_128
```

**Finished.** A curve of the score against the number of columns, for several models and several random draws, with the number that reaches 95 percent of the full gain over chance. Choose columns at random or by a rule that never sees the labels.

### Who does it work for?

**Goal.** One score hides differences between people. Compare young and old, or any other groups that the labels allow.

**First step.** Predict sex in people under 25 and over 50, with equally many women and men in both groups.

```python
import os
import pandas as pd

RAW = "https://raw.githubusercontent.com/epics-lab/BrainFMBench/main"
labels = pd.read_csv(f"{RAW}/labels/NKI.csv")
features = pd.read_csv(f"{RAW}/models/fs_aparc/features/NKI.csv")   # or another folder of models/, a few tables are .parquet
for name, group in {"under_25": labels[labels.age < 25], "over_50": labels[labels.age > 50]}.items():
    people = group.groupby("sex").sample(n=118, random_state=0).subject_id
    os.makedirs(name, exist_ok=True)
    features[features.subject_id.isin(people)].to_csv(f"{name}/NKI.csv", index=False)
```

```bash
python score_my_model.py under_25 --tasks sex
python score_my_model.py over_50 --tasks sex
```

The tool scores each group on its own and gives no place, because the leaderboard tests on everyone.

**Finished.** A table with one row per model and one column per group, repeated for several random draws, and a clear answer to whether the gap is larger than the spread between draws.

## Your own idea

Open an issue with [this form](https://github.com/epics-lab/BrainFMBench/issues/new?template=suggestion.yml), or write on Discord first.

# Protocol

The protocol is identical for every model. Only the frozen features change.

## Two leaderboards

- **Skull stripped** is the main leaderboard. Every model sees the brain only.
- **Whole head** is for entries that also see tissue outside the brain.

Skull, fat and skin can say something about a person that is not in the brain, for example about BMI. So models are compared, ranked and boxed within one leaderboard, never across the two. The FreeSurfer baselines are on both.

Every new model needs a skull stripped entry. A whole head entry is welcome next to it, as a second folder with `skull_stripped: false` in its `model.yaml`. NeuroVFM and FOMO26 AMAES were submitted before this rule and are on the whole head leaderboard until they have been run on skull stripped scans.

## Splits and seeds

For each model, dataset and task, at the full training size:

- a held out test set of 10 percent, drawn with five seeds: 0, 1, 2, 3 and 42
- 5 fold cross validation on the remaining data for each seed, 25 values in total
- where a label comes in matched pairs, as ADHD in ADHD200, autism in ABIDE, diagnosis in UCLA and MCI in MIND, both people of a pair stay on the same side of every split. Split up, a pair would teach the probe the opposite answer

Boxplots show the 25 cross validation values as the box and the five held out results as points. Tables and the heatmap report the held out mean and standard deviation over the five seeds.

## Probes

| Probe | Classification | Regression |
|---|---|---|
| **Linear** | L2 logistic regression | ridge |
| **Random forest** | 200 trees, depth 6 | 200 trees, depth 6 |

The linear probe picks its regularization by an inner 5 fold cross validation on the training data. Dependencies are pinned, scikit-learn 1.7.1, numpy 2.4.2 and pandas 2.2.3, so a rerun gives the same scores. There are two exceptions. The linear probe on classification can move by a few thousandths. And on another kind of processor, such as a Mac, the random forest can come out a little different: two splits of a tree are often equally good, and then the rounding decides. In our smallest dataset, CCNP, that can move a score by up to about 0.03.

The classes of handedness and p factor ≠ 0 are unbalanced. The random forest weights them, the logistic regression does not, so on these two tasks the linear probe predicts the larger class for almost every model and its balanced accuracy is 0.5.

## Metrics

Classification reports **balanced accuracy** and **AUC**. Regression reports **MAE** and **R²**. The site opens on balanced accuracy and MAE, and can switch to AUC and R².

## Ranking

There is no single overall score, but the overview orders its columns automatically:

1. For each row, a model's gain over chance is divided by the best model's gain in that row.
2. Only rows where the best model clears chance by at least 0.1 count. Rows where every model sits near chance, such as most mental health scores today, stay visible but do not change the order.
3. A classification task with fewer than 80 people in its smaller group is shown but never ranked. Its test set holds fewer than 8 of them, so one lucky model could look clearly above chance.
4. Columns are sorted by the average of those values.

The order is recomputed on every rebuild, separately for each probe and registration setting. A box marks the best model in each row; rows where every model ties get no box.

## Versioning

- **New model:** no new version, the leaderboard updates on merge.
- **Minor release:** new datasets, tasks or preprocessing options. Existing numbers do not change.
- **Major release:** a new probe head or cross validation scheme, or any change to existing numbers.

Releases are quarterly. See [Releases](releases.md).

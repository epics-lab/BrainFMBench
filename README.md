<h1 align="center">BrainFMBench</h1>

<p align="center"><strong>A living benchmark for structural brain MRI foundation models</strong></p>

<p align="center">
  <a href="https://papers.miccai.org/miccai-2026-sat/paper/MedAGI_025.pdf"><img src="https://img.shields.io/badge/paper-MICCAI_2026-0b3d91?logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://doi.org/10.5281/zenodo.25017163"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25017163.svg" alt="DOI"></a>
  <a href="https://www.epics-lab.ca/BrainFMBench/"><img src="https://img.shields.io/badge/leaderboard-live-2e8b57" alt="Leaderboard"></a>
  <a href="https://www.epics-lab.ca/BrainFMBench/docs/"><img src="https://img.shields.io/badge/docs-catalog-1f4e3d?logo=materialformkdocs&logoColor=white" alt="Docs"></a>
  <a href="https://huggingface.co/spaces/epics-lab/BrainFMBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Space-ffcc4d" alt="Hugging Face Space"></a>
  <a href="LEADERBOARD.md#models"><img src="https://img.shields.io/badge/%F0%9F%A7%A0_Models-18-e67e22" alt="Models"></a>
  <a href="https://www.epics-lab.ca/BrainFMBench/docs/datasets/"><img src="https://img.shields.io/badge/%F0%9F%93%8A_Datasets-10-a0522d" alt="Datasets"></a>
  <a href="#scoring-protocol"><img src="https://img.shields.io/badge/probes-linear_%C2%B7_random_forest-34495e" alt="Probes"></a>
  <a href=".github/CONTRIBUTING.md"><img src="https://img.shields.io/badge/submissions-open-6a5acd?logo=github&logoColor=white" alt="Submissions open"></a>
  <a href="https://www.epics-lab.ca/BrainFMBench/docs/projects/"><img src="https://img.shields.io/badge/projects-open_to_join-be185d" alt="Projects open to join"></a>
  <a href="tools/voxelqc/"><img src="https://img.shields.io/badge/inspect_inputs-VoxelQC-0e7490" alt="Inspect inputs with VoxelQC"></a>
  <a href="https://discord.gg/zgMEYc7bKa"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FzgMEYc7bKa%3Fwith_counts%3Dtrue&query=%24.approximate_member_count&label=Discord&suffix=%20members&logo=discord&logoColor=white&color=5865F2" alt="Discord"></a>
  <a href="https://github.com/epics-lab/BrainFMBench/actions/workflows/score.yml"><img src="https://img.shields.io/github/actions/workflow/status/epics-lab/BrainFMBench/score.yml?label=scoring&logo=githubactions&logoColor=white" alt="Scoring"></a>
</p>

---

Every model runs as a frozen encoder on the same subjects from five [Reproducible Brain Charts](https://reprobrainchart.github.io) cohorts,
and the same linear and random forest probes predict sex, age, BMI and mental health scores from its features.
To add a model, open a pull request: see [CONTRIBUTING.md](.github/CONTRIBUTING.md). The leaderboard updates automatically.
To see where your model would stand first, [score its features yourself](tools/score_my_model/) on a laptop.
Questions and ideas are welcome on our [Discord](https://discord.gg/zgMEYc7bKa).

Paper: [MICCAI 2026 MedAGI workshop](https://papers.miccai.org/miccai-2026-sat/paper/MedAGI_025.pdf) ·
[Papers with Code](https://paperswithcode.co/paper/132944) · Code MIT, labels and features under the terms of each dataset ([details](labels/README.md))

## Where the models come from

<!-- MAP:START -->

[![Map of the institutions behind the models](figures/models_map.png?v=aca5e80f)](https://www.epics-lab.ca/BrainFMBench/docs/)

45 institutions in 12 countries, from the affiliations of each model's authors. **[Interactive map](https://www.epics-lab.ca/BrainFMBench/docs/)** with links to every model page.

<!-- MAP:END -->

## The leaderboard today

<!-- LEADERBOARD:START -->

[![The BrainFMBench leaderboard: one row per model, one column per task and dataset, the best score of each column boxed. Below it, the datasets that come next with their FreeSurfer scores](figures/leaderboard.png?v=f0dea2a3)](https://www.epics-lab.ca/BrainFMBench/)

**[Interactive version](https://www.epics-lab.ca/BrainFMBench/)**

**Models:** [3D-Neuro-SimCLR](https://www.epics-lab.ca/BrainFMBench/docs/models/simclr3d/) · [AnatCL (Global)](https://www.epics-lab.ca/BrainFMBench/docs/models/anatcl_global/) · [AnatCL (Local)](https://www.epics-lab.ca/BrainFMBench/docs/models/anatcl_local/) · [BrainAxL-B](https://www.epics-lab.ca/BrainFMBench/docs/models/brainaxl-b/) · [BrainIAC](https://www.epics-lab.ca/BrainFMBench/docs/models/brainiac/) · [Dinov3D-neuro](https://www.epics-lab.ca/BrainFMBench/docs/models/dinov3d-neuro/) · [FOMO26 AMAES ResEnc-B](https://www.epics-lab.ca/BrainFMBench/docs/models/fomo26-amaes/) · [Neuro-JEPA-B](https://www.epics-lab.ca/BrainFMBench/docs/models/neuro-jepa/) · [Neuro-JEPA-L](https://www.epics-lab.ca/BrainFMBench/docs/models/neuro-jepa-large/) · [NeuroVFM](https://www.epics-lab.ca/BrainFMBench/docs/models/neurovfm/) · [NiChart-Brain2Vec](https://www.epics-lab.ca/BrainFMBench/docs/models/brain2vec/) · [nnFoundationCNN (tuned)](https://www.epics-lab.ca/BrainFMBench/docs/models/nnfoundation-cnn-tuned/) · [nnFoundationViT](https://www.epics-lab.ca/BrainFMBench/docs/models/nnfoundation-vit/) · [nnFoundationViT (tuned)](https://www.epics-lab.ca/BrainFMBench/docs/models/nnfoundation-vit-tuned/) · [SwinBrain](https://www.epics-lab.ca/BrainFMBench/docs/models/swinbrain/) · [un-CNN](https://www.epics-lab.ca/BrainFMBench/docs/models/uncnn/) · [FS aparc](https://www.epics-lab.ca/BrainFMBench/docs/models/fs_aparc/) · [FS Schaefer](https://www.epics-lab.ca/BrainFMBench/docs/models/fs_schaefer/)

**Paper ready LaTeX table** of every model: [use in your paper](https://www.epics-lab.ca/BrainFMBench/docs/results/#use-in-your-paper)

Full tables with every dataset, task and probe, plus model details: [`LEADERBOARD.md`](LEADERBOARD.md).

<!-- LEADERBOARD:END -->



## Leaderboard

See [`LEADERBOARD.md`](LEADERBOARD.md) for the full table and the [interactive site](https://www.epics-lab.ca/BrainFMBench/)
to switch between the linear and random forest probes and to check sensitivity to rigid versus affine registration.
There are two leaderboards: the main one takes skull stripped input only, and entries that see the whole head are listed
on their own ([why](https://www.epics-lab.ca/BrainFMBench/docs/protocol/#two-leaderboards)).
Scores come from probes on frozen features. The picture above shows the main leaderboard: the held out test mean over
5 seeds with the linear probe, one row per model, with the best score of each column boxed. Tasks where no model is clearly
above chance are hidden there; the site shows them with one click. A † marks a note about the entry, listed in
[`LEADERBOARD.md`](LEADERBOARD.md). The small table below it holds the datasets that come next. The boxplots on the site show 5 fold CV across 5 seeds as
the box and the held out test results as points. Earlier versions stay browsable on the site; see [`CHANGELOG.md`](CHANGELOG.md).

**Releases are quarterly.** New datasets, tasks and preprocessing options are batched into one release every three months; the next is planned for **March 2027**. New models do not wait for a release: they appear on the leaderboard as soon as their PR is merged. Suggestions for datasets, tasks or models are welcome as an [issue](https://github.com/epics-lab/BrainFMBench/issues/new?template=suggestion.yml) or a PR.

## Tasks & data

Models are evaluated on five datasets from the [Reproducible Brain Charts](https://reprobrainchart.github.io) (RBC)
initiative:

- **NKI** — Nathan Kline Institute Rockland Sample (958 subjects)
- **HBN** — Healthy Brain Network (997 subjects)
- **PNC** — Philadelphia Neurodevelopmental Cohort (1439 subjects)
- **BHRC** — Brazil High Risk Cohort (542 subjects)
- **CCNP** — Chinese Color Nest Project (178 subjects)

Next are five open datasets whose labels are ready: **ADHD200** (885 subjects), **PAN** (1136), **ABIDE** (960),
**UCLA** (217) and **MIND** (209). The FreeSurfer baselines for ADHD200, UCLA and ABIDE are already in the
[Coming next](https://www.epics-lab.ca/BrainFMBench/#next) table under the leaderboard; the foundation models follow after January 5, 2027.

The labels of the five RBC datasets are distributed under CC BY-NC-SA 4.0; sources and terms of every label file are in [labels/README.md](labels/README.md).

Tasks: **sex** classification (balanced accuracy and AUC), **age** / **BMI** regression (mean absolute
error and R²), the RBC harmonized **p factor**, **internalizing** and **externalizing** scores as regression
(MAE and R²) on all five datasets, p factor zero vs nonzero classification (balanced accuracy and AUC) on PNC, and
**handedness**, left vs right, as classification (balanced accuracy and AUC) on PNC, HBN and NKI. The next datasets add
**cognition** and **symptoms** as regression, and **ADHD**, **autism**, **psychiatric diagnosis** and **mild cognitive impairment** as
classification of matched pairs. Tasks near chance are shown but not ranked, see [Tasks](https://www.epics-lab.ca/BrainFMBench/docs/tasks/). Inputs are offered with four preprocessing options:
[turboprep](https://github.com/LemuelPuglisi/turboprep) with rigid registration (default), turboprep with
affine registration to MNI 1 mm, [CAT12](https://neuro-jena.github.io/cat/) gray matter maps, and the raw T1w
for models with their own pipeline, which has to remove the skull.

## How it works

BrainFMBench splits the work between a computing cluster and GitHub actions:

```
  contributor PR                     Alliance cluster (Rorqual)        GitHub Actions
  ─────────────                      ────────────────────────         ─────────
  model.yaml                                                          validate PR
  extract.py        ── merge ──▶     extract features    ──▶       score features
  weights.txt                        (on preprocessed data)               │
                                                                       leaderboard
                                                                       updates
```

- **Feature extraction runs on the cluster**, against preprocessed data. Only the resulting feature vectors come back.
- **Scoring runs in CI**, publicly and reproducibly, so anyone can verify how the
  leaderboard numbers were produced.

## Inspecting the inputs

[VoxelQC](tools/voxelqc/), contributed by [Samson Ajadalu](https://github.com/SamsonAjadalu), is a local browser tool
for reviewing the MRI inputs before feature extraction. It shows the raw T1w next to a preprocessed version of the
same subject, and lets you rate scans, flag problems and export the decisions.

[![Raw T1w next to the TurboPrep affine output in VoxelQC](tools/voxelqc/screenshots/raw-vs-affine.png)](tools/voxelqc/)

<sub>Example scan from the Healthy Brain Network, distributed by [Reproducible Brain Charts](https://reprobrainchart.github.io/).</sub>

## Repository layout

```
models/<name>/          submitted models (model.yaml + features, or + extract.py)
labels/<DS>.csv         shared task labels per dataset (see labels/README.md)
eval/scorer.py          the downstream probing protocol
scripts/                scoring, leaderboard, docs, and submission validation
docs/                   the docs site; model and dataset pages are generated
figures/                the pictures above, rebuilt with every update
tests/                  tests of the scorer and the submission check
cluster/                the async cluster runner (reap/sow) + sbatch template
tools/voxelqc/          interactive QC of raw and preprocessed inputs (VoxelQC)
tools/score_my_model/   score your own features on a laptop, unofficially
example-submission/     a minimal, working submission you can copy
.github/workflows/      validation, scoring, and cluster-extraction workflows
```

## Contributing a model

See [`CONTRIBUTING.md`](.github/CONTRIBUTING.md) for the full guide. In short, open a PR
adding `models/<your-model>/` with:

- **`model.yaml`** — metadata (name, preprocessing, embedding_dim, datasets, tasks)
- **`extract.py`** — defines `extract(input_dir, output_csv, weights_dir)`
- **`weights.txt`** — direct-download URL(s) to your checkpoint(s) (Hugging Face,
  Zenodo, etc.)
- **`requirements.txt`** — optional; pinned dependencies. If present, extraction
  runs in an isolated virtualenv built from it rather than the shared cluster
  environment.

Copy [`example-submission/`](example-submission/) as a starting point. A PR
validation check runs your `extract.py` on a synthetic volume before anything
touches the cluster. Because extraction runs on our allocation, only
maintainer-reviewed submissions are executed.

## Scoring protocol

For each model / dataset / task, at the full training size:

- **Box** = 5-fold cross-validation across 5 seeds (25 values)
- **Points** = held-out test result for the same 5 seeds
- Two probes on the same splits: a RandomForest (200 trees, depth 6) and a linear probe
  (ridge for regression, L2 logistic regression for classification, regularization chosen
  by inner 5 fold CV on the training data)
- Classification reports balanced accuracy and AUC; regression reports MAE and R²

Dependencies are pinned (scikit-learn 1.7.1, numpy 2.4.2, pandas 2.2.3), so a rerun gives
the same scores. A few linear probe scores on classification can move by a few thousandths.

## Citation

If you use BrainFMBench, please cite:

```bibtex
@inproceedings{encin2026comparative,
  author    = {Encin, Arel and Gilmore, Asa and Rokem, Ariel and Dickie, Erin and Glatard, Tristan},
  title     = {A Comparative Evaluation of Structural {MRI} Foundation Models for Age, Sex, and Body-Mass Index Predictions},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- {MICCAI} 2026 Workshops and Challenges},
  series    = {Lecture Notes in Computer Science},
  volume    = {17261},
  publisher = {Springer},
  year      = {2026},
  note      = {MedAGI workshop, accepted version},
  url       = {https://papers.miccai.org/miccai-2026-sat/MedAGI_025.html}
}
```

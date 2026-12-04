<h1 align="center">BrainFMBench</h1>

<p align="center"><strong>A living benchmark for structural brain MRI foundation models</strong></p>

<p align="center">
  <a href="https://papers.miccai.org/miccai-2026-sat/paper/MedAGI_025.pdf"><img src="https://img.shields.io/badge/paper-MICCAI_2026_MedAGI-0b3d91?logo=adobeacrobatreader&logoColor=white" alt="Paper"></a>
  <a href="https://www.epics-lab.ca/BrainFMBench/"><img src="https://img.shields.io/badge/leaderboard-live-2e8b57" alt="Leaderboard"></a>
  <a href="https://www.epics-lab.ca/BrainFMBench/docs/"><img src="https://img.shields.io/badge/docs-catalog-1f4e3d?logo=materialformkdocs&logoColor=white" alt="Docs"></a>
  <a href="https://huggingface.co/spaces/epics-lab/BrainFMBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Space-ffcc4d" alt="Hugging Face Space"></a>
  <a href="LEADERBOARD.md#models"><img src="https://img.shields.io/badge/%F0%9F%A7%A0_Models-15-e67e22" alt="Models"></a>
  <a href="#scoring-protocol"><img src="https://img.shields.io/badge/probes-linear_%C2%B7_random_forest-34495e" alt="Probes"></a>
  <a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/submissions-open-6a5acd?logo=github&logoColor=white" alt="Submissions open"></a>
  <a href="https://github.com/epics-lab/BrainFMBench/actions/workflows/score.yml"><img src="https://img.shields.io/github/actions/workflow/status/epics-lab/BrainFMBench/score.yml?label=scoring&logo=githubactions&logoColor=white" alt="Scoring"></a>
</p>

---

Every model runs as a frozen encoder on the same subjects from five [Reproducible Brain Charts](https://reprobrainchart.github.io) cohorts,
and the same linear and random forest probes predict sex, age, BMI and mental health scores from its features.
To add a model, open a pull request: see [CONTRIBUTING.md](CONTRIBUTING.md). The leaderboard updates automatically.

Paper: [MICCAI 2026 MedAGI workshop](https://papers.miccai.org/miccai-2026-sat/paper/MedAGI_025.pdf) ·
[Papers with Code](https://paperswithcode.co/paper/132944) · Code MIT, labels CC BY-NC-SA 4.0 ([details](labels/README.md))

## Where the models come from

<!-- MAP:START -->

33 institutions behind the models on the leaderboard, from each model's paper. Click a pin for its models; the [docs](https://www.epics-lab.ca/BrainFMBench/docs/models/) have the same map with links to every model page.

```geojson
{"type": "FeatureCollection", "features": [
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [8.6719, 49.4157]}, "properties": {"Institution": "German Cancer Research Center (DKFZ)", "City": "Heidelberg, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [8.6655, 49.4178]}, "properties": {"Institution": "Heidelberg University and Heidelberg University Hospital", "City": "Heidelberg, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.1, 50.6993]}, "properties": {"Institution": "University Hospital Bonn", "City": "Bonn, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.108, 50.701]}, "properties": {"Institution": "German Center for Neurodegenerative Diseases (DZNE)", "City": "Bonn, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [11.017, 49.586]}, "properties": {"Institution": "Siemens Healthineers", "City": "Erlangen, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [11.5679, 48.1497]}, "properties": {"Institution": "Technical University of Munich and Munich Center for Machine Learning", "City": "Munich, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [11.575, 48.137]}, "properties": {"Institution": "Floy GmbH", "City": "Munich, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [11.5946, 48.2219]}, "properties": {"Institution": "Helmholtz Munich", "City": "Neuherberg, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [13.504, 52.6286]}, "properties": {"Institution": "Max-Delbrück-Centrum für Molekulare Medizin", "City": "Berlin, Germany", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.5833, 47.5616]}, "properties": {"Institution": "University Hospital Basel", "City": "Basel, Switzerland", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-0.1186, 51.4988]}, "properties": {"Institution": "King's College London", "City": "London, United Kingdom", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [54.6161, 24.4335]}, "properties": {"Institution": "Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)", "City": "Abu Dhabi, United Arab Emirates", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-71.0525, 42.3743]}, "properties": {"Institution": "A.A. Martinos Center for Biomedical Imaging, Massachusetts General Hospital and Harvard Medical School", "City": "Boston, USA", "Models": "nnFoundationCNN (tuned), nnFoundationViT, nnFoundationViT (tuned)", "Paper": "https://arxiv.org/abs/2609.26924"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-73.9739, 40.7421]}, "properties": {"Institution": "New York University and NYU Grossman School of Medicine", "City": "New York, USA", "Models": "Neuro-JEPA-B, Neuro-JEPA-L", "Paper": "https://arxiv.org/abs/2606.14957"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-75.9696, 42.0894]}, "properties": {"Institution": "State University of New York at Binghamton", "City": "Binghamton, USA", "Models": "Neuro-JEPA-B, Neuro-JEPA-L", "Paper": "https://arxiv.org/abs/2606.14957"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-122.1755, 37.4334]}, "properties": {"Institution": "Stanford University", "City": "Stanford, USA", "Models": "Neuro-JEPA-B, Neuro-JEPA-L", "Paper": "https://arxiv.org/abs/2606.14957"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-71.1075, 42.3368]}, "properties": {"Institution": "Mass General Brigham, Dana-Farber Cancer Institute, Brigham and Women's Hospital, Boston Children's Hospital and Harvard Medical School", "City": "Boston, USA", "Models": "BrainIAC", "Paper": "https://doi.org/10.1038/s41593-026-02202-6"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-73.9566, 40.7642]}, "properties": {"Institution": "Memorial Sloan Kettering Cancer Center", "City": "New York, USA", "Models": "BrainIAC", "Paper": "https://doi.org/10.1038/s41593-026-02202-6"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-75.1984, 39.9496]}, "properties": {"Institution": "University of Pennsylvania", "City": "Philadelphia, USA", "Models": "BrainIAC", "Paper": "https://doi.org/10.1038/s41593-026-02202-6"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-75.194, 39.9489]}, "properties": {"Institution": "Children's Hospital of Philadelphia", "City": "Philadelphia, USA", "Models": "BrainIAC", "Paper": "https://doi.org/10.1038/s41593-026-02202-6"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-122.4583, 37.7631]}, "properties": {"Institution": "University of California, San Francisco", "City": "San Francisco, USA", "Models": "BrainIAC", "Paper": "https://doi.org/10.1038/s41593-026-02202-6"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [5.7144, 50.8355]}, "properties": {"Institution": "Maastricht University", "City": "Maastricht, Netherlands", "Models": "BrainIAC", "Paper": "https://doi.org/10.1038/s41593-026-02202-6"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [104.064, 30.6427]}, "properties": {"Institution": "West China Hospital of Sichuan University and Research Unit of Psychoradiology, Chinese Academy of Medical Sciences", "City": "Chengdu, China", "Models": "SwinBrain", "Paper": "https://doi.org/10.1016/j.ebiom.2025.105773"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-2.9663, 53.4061]}, "properties": {"Institution": "University of Liverpool", "City": "Liverpool, United Kingdom", "Models": "SwinBrain", "Paper": "https://doi.org/10.1016/j.ebiom.2025.105773"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [7.6593, 45.0893]}, "properties": {"Institution": "University of Turin", "City": "Turin, Italy", "Models": "AnatCL (Global), AnatCL (Local)", "Paper": "https://arxiv.org/abs/2408.07079"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [2.147, 48.7232]}, "properties": {"Institution": "NeuroSpin, CEA Saclay", "City": "Saclay, France", "Models": "AnatCL (Global), AnatCL (Local)", "Paper": "https://arxiv.org/abs/2408.07079"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-73.5772, 45.5048]}, "properties": {"Institution": "McGill University", "City": "Montreal, Canada", "Models": "3D-Neuro-SimCLR", "Paper": "https://arxiv.org/abs/2509.10620"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-73.6136, 45.5309]}, "properties": {"Institution": "Mila - Quebec Artificial Intelligence Institute", "City": "Montreal, Canada", "Models": "3D-Neuro-SimCLR", "Paper": "https://arxiv.org/abs/2509.10620"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-75.1965, 39.9502]}, "properties": {"Institution": "Center for Biomedical Image Computing and Analytics (CBICA), Perelman School of Medicine, University of Pennsylvania", "City": "Philadelphia, USA", "Models": "NiChart-Brain2Vec", "Paper": "https://arxiv.org/abs/2610.28411"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-122.3035, 47.6553]}, "properties": {"Institution": "University of Washington", "City": "Seattle, USA", "Models": "Dinov3D-neuro", "Paper": "https://huggingface.co/huggingbrain/Dinov3d-Neuro"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-79.3992, 43.6587]}, "properties": {"Institution": "Krembil Centre for Neuroinformatics, CAMH", "City": "Toronto, Canada", "Models": "un-CNN", "Paper": "https://doi.org/10.64898/2026.06.07.730652"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-79.3957, 43.6629]}, "properties": {"Institution": "University of Toronto", "City": "Toronto, Canada", "Models": "un-CNN", "Paper": "https://doi.org/10.64898/2026.06.07.730652"}},
{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-73.5788, 45.4972]}, "properties": {"Institution": "Concordia University", "City": "Montreal, Canada", "Models": "un-CNN", "Paper": "https://doi.org/10.64898/2026.06.07.730652"}}
]}
```

<!-- MAP:END -->

## The leaderboard today

<!-- LEADERBOARD:START -->

[![BrainFMBench overview](leaderboard_overview.png?v=b0b4c1cf)](https://www.epics-lab.ca/BrainFMBench/)

**[Interactive version](https://www.epics-lab.ca/BrainFMBench/)**

**Models:** [3D-Neuro-SimCLR](https://www.epics-lab.ca/BrainFMBench/docs/models/simclr3d/) · [AnatCL (Global)](https://www.epics-lab.ca/BrainFMBench/docs/models/anatcl_global/) · [AnatCL (Local)](https://www.epics-lab.ca/BrainFMBench/docs/models/anatcl_local/) · [BrainIAC](https://www.epics-lab.ca/BrainFMBench/docs/models/brainiac/) · [Dinov3D-neuro](https://www.epics-lab.ca/BrainFMBench/docs/models/dinov3d-neuro/) · [Neuro-JEPA-B](https://www.epics-lab.ca/BrainFMBench/docs/models/neuro-jepa/) · [Neuro-JEPA-L](https://www.epics-lab.ca/BrainFMBench/docs/models/neuro-jepa-large/) · [NiChart-Brain2Vec](https://www.epics-lab.ca/BrainFMBench/docs/models/brain2vec/) · [nnFoundationCNN (tuned)](https://www.epics-lab.ca/BrainFMBench/docs/models/nnfoundation-cnn-tuned/) · [nnFoundationViT](https://www.epics-lab.ca/BrainFMBench/docs/models/nnfoundation-vit/) · [nnFoundationViT (tuned)](https://www.epics-lab.ca/BrainFMBench/docs/models/nnfoundation-vit-tuned/) · [SwinBrain](https://www.epics-lab.ca/BrainFMBench/docs/models/swinbrain/) · [un-CNN](https://www.epics-lab.ca/BrainFMBench/docs/models/uncnn/) · [FS aparc](https://www.epics-lab.ca/BrainFMBench/docs/models/fs_aparc/) · [FS Schaefer](https://www.epics-lab.ca/BrainFMBench/docs/models/fs_schaefer/)

**Paper ready LaTeX table** of every model: [use in your paper](https://www.epics-lab.ca/BrainFMBench/docs/results/#use-in-your-paper)

Full tables with every dataset, task and probe, plus model details: [`LEADERBOARD.md`](LEADERBOARD.md).

<!-- LEADERBOARD:END -->



## Leaderboard

See [`LEADERBOARD.md`](LEADERBOARD.md) for the full table and the [interactive site](https://www.epics-lab.ca/BrainFMBench/)
to switch between the linear and random forest probes and to check sensitivity to rigid versus affine registration.
Scores come from probes on frozen features. The overview heatmap shows the held out test mean over
5 seeds, with the best model in each row boxed; the boxplots show 5 fold CV across 5 seeds as the box and
the held out test results as points. Earlier versions stay browsable on the site; see [`CHANGELOG.md`](CHANGELOG.md).

**Releases are quarterly.** New datasets, tasks and preprocessing options are batched into one release every three months; the next is planned for **March 2027**. New models do not wait for a release: they appear on the leaderboard as soon as their PR is merged. Suggestions for datasets, tasks or models are welcome as an [issue](https://github.com/epics-lab/BrainFMBench/issues/new?template=suggestion.yml) or a PR.

## Tasks & data

Models are evaluated on five datasets from the [Reproducible Brain Charts](https://reprobrainchart.github.io) (RBC)
initiative:

- **NKI** — Nathan Kline Institute Rockland Sample (958 subjects)
- **HBN** — Healthy Brain Network (997 subjects)
- **PNC** — Philadelphia Neurodevelopmental Cohort (1439 subjects)
- **BHRC** — Brazil High Risk Cohort (542 subjects)
- **CCNP** — Chinese Color Nest Project (178 subjects)

Labels are derived from RBC and distributed under CC BY-NC-SA 4.0; see [labels/README.md](labels/README.md).

Tasks: **sex** classification (balanced accuracy and AUC), **age** / **BMI** regression (mean absolute
error and R²), the RBC harmonized **p factor**, **internalizing** and **externalizing** scores as regression
(MAE and R²) on all five datasets, p factor zero vs nonzero classification (balanced accuracy and AUC) on PNC, and
**handedness**, left vs right, as classification (balanced accuracy and AUC) on PNC, HBN and NKI. Inputs are offered with four preprocessing options:
[turboprep](https://github.com/LemuelPuglisi/turboprep) with rigid registration (default), turboprep with
affine registration to MNI 1 mm, [CAT12](https://neuro-jena.github.io/cat/) gray matter maps, and the raw T1w
for models with their own pipeline.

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

## Repository layout

```
models/<name>/          submitted models (model.yaml + features, or + extract.py)
labels/<DS>.csv         shared task labels per dataset (see labels/README.md)
eval/scorer.py          the downstream probing protocol
scripts/                scoring, leaderboard, and submission validation
cluster/                the async cluster runner (reap/sow) + sbatch template
example-submission/     a minimal, working submission you can copy
.github/workflows/      validation, scoring, and cluster-extraction workflows
```

## Contributing a model

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full guide. In short, open a PR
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

Dependencies are pinned (scikit-learn 1.7.1, numpy 2.4.2, pandas 2.2.3) so the
leaderboard is reproducible run to run.

## Citation

If you use BrainFMBench, please cite:

```bibtex
@inproceedings{encin2026comparative,
  author    = {Encin, Arel and Gilmore, Asa and Rokem, Ariel and Dickie, Erin and Glatard, Tristan},
  title     = {A Comparative Evaluation of Structural {MRI} Foundation Models for Age, Sex, and Body-Mass Index Predictions},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- {MICCAI} 2026 Satellite Events. Foundation Models, World Models, and Multimodal Learning (I)},
  series    = {Lecture Notes in Computer Science},
  volume    = {17261},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-43331-2_13}
}
```

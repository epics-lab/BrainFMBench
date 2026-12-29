# Contributing a model to BrainFMBench

BrainFMBench evaluates **frozen features** from brain MRI models on five
Reproducible Brain Charts datasets (NKI, HBN, PNC, BHRC, CCNP) across eight tasks:
sex, age, BMI, handedness, p factor, p factor nonzero, internalizing and
externalizing. You submit your model; we run feature extraction on our cluster
against preprocessed data (turboprep, turboprep-affine, CAT12 or raw), then score
the returned features. ADHD200, PAN, UCLA, MIND and ABIDE come next, with new tasks such as cognition, ADHD and autism. Leave
them out of `datasets` and `tasks` for now, we add them to every model once the scans are preprocessed.

## What you submit

Open a Pull Request adding one folder under `models/`:

```
models/<your-model>/
  model.yaml        # metadata
  extract.py        # your feature-extraction code (fixed interface, see below)
  weights.txt       # direct-download URL(s) to your checkpoint(s)
  requirements.txt  # optional; pinned dependencies for your extract.py
```

You do **not** upload weights to this repo. Host them yourself and list the
URL(s); we download them at run time.

See `example-submission/` for a minimal, working template you can copy.

## `extract.py` — the interface

Your `extract.py` must define exactly this function:

```python
def extract(input_dir, output_csv, weights_dir):
    ...
```

- **`input_dir`** — a directory of preprocessed volumes, one folder per subject:
  `<input_dir>/<subject_id>/normalized.nii.gz`. (This is turboprep output.)

  **CAT12.** Set `preprocessing: cat12` to receive the CAT12 VBM modulated grey
  matter map instead: `<input_dir>/<subject_id>/mwp1.nii`.

  **Affine registration.** Set `preprocessing: turboprep-affine` for turboprep
  with affine registration to MNI 1 mm, shape 193 × 229 × 193. Its `normalized.nii.gz` is z scored with background near
  −60, so mask with the accompanying `mask.nii.gz`, not `img > 0`.

  **Your own preprocessing.** Set `preprocessing: raw` to receive the
  unprocessed T1 instead: `<raw_dir>/<subject_id>/T1w.nii.gz`. Scans come
  straight from the scanner, so shapes and voxel sizes vary by site
  (e.g. 1 mm or 0.8 mm). Add a `preprocess.py` next to `extract.py`:

  ```python
  def preprocess(raw_dir, out_dir):
      # read  <raw_dir>/<subject_id>/T1w.nii.gz
      # write <out_dir>/<subject_id>/<any files your extract.py reads>
  ```

  It runs once per dataset before `extract`, and `extract` then receives
  `out_dir` as its `input_dir`. The output is cached and only rebuilt when
  `preprocess.py` changes. Without `preprocess.py`, `extract` receives the
  raw folder directly. Set `walltime` in `model.yaml` to cover preprocessing,
  and list any tools beyond pip packages (ANTs, FSL, ...) in your PR.
  If preprocessing cannot run on the validator's tiny random test volume,
  set `cluster_only: true`.

  **Remove the skull.** The main leaderboard takes skull stripped input only.
  The other three options already are. With `raw`, your `preprocess.py` has to
  do it, and `model.yaml` has to say so with `skull_stripped: true`. A whole head
  entry is welcome in addition, as a second folder with `skull_stripped: false`;
  it is listed on the whole head leaderboard.
- **`weights_dir`** — a directory containing the checkpoint file(s) downloaded
  from your `weights.txt`.
- **`output_csv`** — write features here as `subject_id,f0,f1,...,fN`,
  one row per subject.

Extract **frozen features only** (a forward pass / embedding). Do not train.
Determinism is expected — set your seeds.

## `model.yaml`

```yaml
name: My Model
authors:
  - Lastname, F., et al.
submitted_by: Your Name
description: one-line description
preprocessing: turboprep        # turboprep (default), turboprep-affine, cat12, or raw
skull_stripped: true            # only needed with raw
embedding_dim: 768              # your feature dimension
architecture: short description
paper: https://...              # paper or preprint (DOI, arXiv, bioRxiv)
model_card: https://...         # e.g. Hugging Face model page
code: https://...               # public code repository
project: https://...            # optional: project or platform the model is part of
datasets: [NKI, HBN, PNC, BHRC, CCNP]
tasks: [sex, age, bmi, p_factor_nonzero, p_factor, internalizing, externalizing, handedness]
```

`paper`, `model_card` and `code` are shown as links on the leaderboard, so please
include whichever exist. If you are an author of the benchmark or the model was
designed or tuned on one of the benchmark datasets, add a `note:` explaining it;
it is shown as a footnote next to your results.

If your pretraining data included any of the benchmark datasets, list them so readers
know those scores may be optimistic; they are shown on your model's page:

```yaml
pretraining_overlap: [NKI, HBN]
```

Optional fields for running on our cluster:

```yaml
cluster_only: true        # skip the validator's synthetic run, e.g. weights that need staging or tools beyond pip
gpus: 1                   # default 0
cpus: 4
walltime: "12:00:00"      # per dataset, including preprocessing
weights_prestaged: true   # we stage the checkpoint on the cluster by hand
venv_prestaged: true      # we build the environment on the cluster, e.g. when it needs internet access
```

## Map entry

The docs and README show a map of the institutions behind each model. Add a block for your
model to `docs/institutions.yaml`, listing every institution in your paper's author
affiliations, with the paper link and campus coordinates:

```yaml
- models: [My Model]            # the name in your model.yaml
  source: https://arxiv.org/abs/...
  institutions:
    - {name: My University, city: "City, Country", lat: 43.66, lon: -79.40}
```

## `weights.txt`

One direct-download URL per line. Supported hosts:

- Hugging Face — use the `/resolve/` URL, e.g.
  `https://huggingface.co/<user>/<model>/resolve/main/checkpoint.pth`
- Zenodo, GitHub Releases, or an institutional raw link (`/-/raw/`)

Not supported: Google Drive, Dropbox, or `/blob/` viewer pages (they return
HTML, not the file). Multi-file checkpoints: one URL per line.

## The evaluation environment

By default your code runs in a shared PyTorch environment on the cluster.
Available packages include: **torch, torchvision, monai, nibabel, numpy, scipy,
scikit-learn, pandas, nilearn, einops, SimpleITK, tqdm** and more.

If your model needs versions that differ from the shared environment, add a
`requirements.txt` to your submission folder. When present, extraction runs in
an isolated virtualenv built from that file instead of the shared environment.
Pin exact versions:

```
torch==2.4.0
monai==1.3.0
```

Every package must be available in the Alliance wheelhouse — cluster compute
nodes have no outbound network, so PyPI is unreachable at build time. Check
availability at https://docs.alliancecan.ca/wiki/Available_Python_wheels before
submitting. If something you need is missing, open an issue and we will work
out an alternative. For quick questions, ask in #model-submissions on our
[Discord](https://discord.gg/zgMEYc7bKa). The venv is built once per submission, reused across
datasets, and rebuilt only when `requirements.txt` changes.

## What happens after you open the PR

1. Automated validation checks your submission is well-formed (yaml parses,
   `extract.py` defines `extract(...)`, weights URLs are direct download links). If you supplied
   a `requirements.txt`, your `extract.py` is run against a synthetic volume
   inside an environment built from it.
2. A maintainer reviews and merges.
3. On merge, extraction runs on the cluster; the resulting features are scored
   and the leaderboard updates automatically. Your model page has an optional
   "Evaluated on BrainFMBench" badge for your README.
4. Join our [Discord](https://discord.gg/zgMEYc7bKa): your model gets its own channel and an
   author role, so the community can discuss your results with you.

Because extraction runs on our allocation, only maintainer-approved submissions
are executed — we never run unreviewed code automatically.

## Versioning

Results are versioned so every number can be cited and reproduced.

- **New model:** no new version. The leaderboard updates on merge.
- **Minor release, e.g. 1.1:** new datasets, tasks or preprocessing options. Existing numbers do not change.
- **Major release, e.g. 2.0:** a new probe head or CV scheme, or any change to existing numbers, such as label corrections.

Each release is tagged, listed in [CHANGELOG.md](../CHANGELOG.md) and archived on Zenodo with a DOI.

Releases are quarterly: changes to datasets, tasks, preprocessing or scoring are collected and released together every three months, with the next release planned for March 2027. Suggestions are welcome as an [issue](https://github.com/epics-lab/BrainFMBench/issues/new?template=suggestion.yml) or a PR; suggestions received before a release are considered for it.

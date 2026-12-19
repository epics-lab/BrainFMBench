# VoxelQC

[VoxelQC](https://github.com/SamsonAjadalu/VoxelQC) provides a local browser workspace for neuroimaging quality control. In BrainFMBench, researchers can inspect MRI inputs before feature extraction, compare preprocessing variants for the same subject, and record QC decisions and ratings. The example workspace demonstrates raw T1 versus TurboPrep affine using HBN and its existing expert QC ratings. VoxelQC is an optional, separately maintained tool for visual quality control, independent of the BrainFMBench scoring pipeline.

## Installation

Requires Python 3.12 or later and a browser with WebGL2. From the BrainFMBench repository root, install the pinned VoxelQC package.

```bash
python3 -m venv "$HOME/.venvs/brainfmbench-voxelqc"
source "$HOME/.venvs/brainfmbench-voxelqc/bin/activate"
python -m pip install -r tools/voxelqc/requirements.txt
```

## Usage

### BrainFMBench datasets

The [example workspace](workspace.example.yaml) follows the [BrainFMBench preprocessing layout](../../docs/preprocessing.md). Raw and affine inputs are matched by subject directory name.

```text
HBN/
  study-HBN_desc-T1_qc.tsv
  raw/<subject>/T1w.nii.gz
  turboprep-affine/<subject>/normalized.nii.gz
```

For expert ratings, place the original RBC QC table in the dataset root. The workspace matches its ratings by subject ID.

Replace `/path/to/HBN` with the dataset directory and launch the viewer.

```bash
voxelqc tools/voxelqc/workspace.example.yaml --root /path/to/HBN
```

Open <http://127.0.0.1:8842> once the workspace is ready. If VoxelQC is running on a remote host, forward the port to your local machine.

```bash
ssh -N -L 8842:127.0.0.1:8842 user@host
```

### RBC HBN BIDS data

Use the [BIDS workspace](workspace.rbc.example.yaml) with scans from [ReproBrainChart/HBN_BIDS](https://github.com/ReproBrainChart/HBN_BIDS).

```bash
voxelqc tools/voxelqc/workspace.rbc.example.yaml --root /path/to/HBN_BIDS
```

The workspace reads the original expert QC table, `study-HBN_desc-T1_qc.tsv`, and displays its values in **QC information**. These ratings describe the raw T1 acquisition and are shown alongside the affine output for context. The table matches by participant and session.

For paired review, link the corresponding affine output as `sub-<subject>/ses-<session>/hdbet_affine/normalized.nii.gz`, or edit the image path in the YAML to match your output layout. Verify that both images come from the same acquisition.

## Review and export

1. Select **Raw T1** to review the original scan or **TurboPrep affine** to review the normalized image alongside the raw scan. The comparison opens side by side by default. The raw T1 is in native space, while the affine output is registered to MNI space.
2. Inspect the case in **Interactive** or **Mosaic**. Use **Ratings** to score the input and **Pass** or **Flag** to record a review decision. Flagged cases can include a reason and notes.
3. Choose **Export QC results** to download `voxelqc_reviews.csv`.

The example rating scale is 0 (Poor), 1 (Borderline), and 2 (Good). Edit the YAML to customize it. Manual ratings are independent of the review decision and of the RBC expert ratings.

Each exported row represents one task and case. The `dataset` column identifies the dataset directory name and `task` identifies the input type. Session and run columns are populated when the workspace defines those identifiers. The export also includes saved view evidence. Selected columns are shown below.

```csv
dataset,task,subject,session,run,status,reason,notes,rating.quality.score,rating.quality.label
HBN,Raw T1,subject-001,,,Passed,,,2,Good
HBN,TurboPrep affine,subject-001,,,Flagged,Field of view,Cortex cut off,0,Poor
```

Reviews are stored in `~/.local/share/voxelqc` by default and can be resumed by reopening the same workspace. Use `--state /path/to/review-state` to select a persistent review directory.

Only share screenshots, participant identifiers, or exports when permitted by the dataset's terms.

## Example review

Both screenshots show the same HBN participant and session, with raw T1 on the left and the TurboPrep affine T1 (`normalized.nii.gz`) on the right.

**Interactive review**

![Raw versus TurboPrep affine in Interactive mode](screenshots/raw-vs-affine.png)

**Mosaic review**

![Raw versus TurboPrep affine in Mosaic mode](screenshots/raw-vs-affine-mosaic.png)

Example scans from the Healthy Brain Network (HBN), distributed by Reproducible Brain Charts (RBC).

See the [VoxelQC configuration guide](https://github.com/SamsonAjadalu/VoxelQC/blob/v0.1.1/docs/configuration.md) for additional task, metadata and rating options.

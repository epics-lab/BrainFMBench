# Preprocessing

Models choose their input with `preprocessing:` in `model.yaml`. Every option covers the same subjects, so models are compared on identical people.

<div class="grid cards" markdown>

-   :material-axis-arrow:{ .lg } **turboprep**, the default

    ---

    Skull stripped T1w from [turboprep](https://github.com/LemuelPuglisi/turboprep), rigidly registered, intensity normalized. Head size is preserved.

    `<input_dir>/<subject>/normalized.nii.gz`

-   :material-resize:{ .lg } **turboprep-affine**

    ---

    The same pipeline with affine registration to MNI 1 mm, shape 193 × 229 × 193. Head size is normalized away.

    Z scored with background near −60: mask with `mask.nii.gz`, never `img > 0`.

-   :material-brain:{ .lg } **cat12**

    ---

    [CAT12](https://neuro-jena.github.io/cat/) modulated grey matter maps, for models trained on voxel based morphometry.

    `<input_dir>/<subject>/mwp1.nii`

-   :material-file-image-outline:{ .lg } **raw**

    ---

    The unprocessed T1w for models with their own pipeline, which has to [remove the skull](protocol.md#two-leaderboards). Add a `preprocess.py`; it runs once per dataset and its output is cached.

    `<raw_dir>/<subject>/T1w.nii.gz`

</div>

## Inspect the scans

[VoxelQC](voxelqc.md) shows the raw T1w next to a preprocessed version of the same subject in your browser, so you can rate scans and flag problems before extracting features.

## Registration sensitivity

Several models were also run on the other turboprep registration. The leaderboard shows every model on its own preprocessing by default; the **Swap rigid and affine registration** checkbox on the [leaderboard](https://www.epics-lab.ca/BrainFMBench/) switches those models to the other one, which shows how much a result depends on registration.

FreeSurfer baselines use the Reproducible Brain Charts FreeSurfer outputs, with Desikan Killiany and Schaefer 400 regional features. ADHD200 and UCLA use the FreeSurfer results shared with those datasets, ABIDE the public FreeSurfer 6 results of Tim Schäfer. For these three, the Schaefer regions were transferred to each person's surface through the registered sphere.

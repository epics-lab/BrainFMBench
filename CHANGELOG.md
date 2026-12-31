# Changelog

BrainFMBench follows the release policy in [CONTRIBUTING.md](.github/CONTRIBUTING.md#versioning).

## Unreleased

- Tool: `tools/score_my_model` scores a table of features on a laptop with the benchmark's own code and shows the place a model would have. The result is unofficial. It comes with a notebook and a docs page. No scores change
- Docs: a [Projects](https://www.epics-lab.ca/BrainFMBench/docs/projects/) page lists the work that anyone can join, with a badge in the README
- New open dataset, labels first: ABIDE, 960 people of ABIDE I from 17 sites, with a new autism task in 339 matched pairs and both FreeSurfer baselines. It joins the leaderboard once the models are scored on it. No scores change
- New open datasets, labels first: ADHD200 with a new ADHD task, PAN, UCLA and MIND each have a page in the docs. ADHD200 and UCLA start with both FreeSurfer baselines. They join the leaderboard once the models are scored on them. No scores change
- New tasks for the next datasets: cognition (ADHD200, UCLA, MIND), symptoms (UCLA, MIND), psychiatric diagnosis in matched pairs (UCLA) and mild cognitive impairment in matched pairs (MIND). BMI is added for UCLA and handedness for ADHD200. No scores change
- Chance level of MAE: computed on the same test people as the models. It was off for PNC, which changes the color of its age, BMI and mental health scores a little and swaps two neighboring models in one view (random forest, swapped registration). No model score changes
- Leaderboard page: both tables end with a row for chance, the score of always predicting the mean or the larger group. The FreeSurfer tables in the docs show it too. No scores change
- Ranking: a classification task with fewer than 80 people in its smaller group is shown but never ranked. This changes nothing on the current leaderboard
- Scoring: a push that only adds tasks no longer starts a full rescore
- ADHD200: 25 people from NeuroIMAGE are left out, because the table says their data needs permission to use. The sex and age scores of the two FreeSurfer baselines change, ADHD does not, since none of the 25 is in a matched pair
- ADHD200: eight people without FreeSurfer results are left out, so the baselines and the models are tested on the same 885 people. The scores of the baselines and the chance level do not change
- Leaderboard page: a Coming next table under the leaderboard shows the new datasets with their FreeSurfer scores. The foundation models follow after January 5, 2027
- README and docs home: a picture of the current leaderboard replaces the old heatmap and is retaken with every build. The leaderboard page names the datasets that come next, and the datasets badge counts them
- Scoring: labels that come in matched pairs keep both people of a pair on the same side of every split
- Site: a scoring run that had to wait builds the site from the newest results
- Two leaderboards: the main one takes skull stripped input only, and entries that see the whole head are compared on their own (discussion #122). NeuroVFM and FOMO26 AMAES move to the whole head leaderboard until they have been run on skull stripped scans. New models need a skull stripped entry, and `preprocessing: raw` has to state `skull_stripped` in model.yaml. No scores change, but ranks and best models do
- Site: new leaderboard page in the style of the docs, with the same navigation, a light and dark theme and the BrainFMBench logo. Models are rows and can be sorted by any column, scores can be grouped by task or dataset, and columns where no model is clearly above chance are hidden until "Show every task" is on. No scores change
- Docs: the Leaderboard tab opens the interactive leaderboard; the LaTeX tables moved to About, at the same address
- Site: shared links show the BrainFMBench logo card instead of a crop of the heatmap
- Docs: VoxelQC has its own page under Datasets, built from `tools/voxelqc/README.md`
- un-CNN: the note next to its scores now says that its architecture was optimized on NKI
- Docs: every model page has an "Evaluated on BrainFMBench" badge that model authors can add to their README. It shows no score or rank
- AnatCL (Global) and AnatCL (Local): the five fold checkpoints are scored as five separate encoders, one probe each, and the reported metrics are the mean over folds, as specified by the AnatCL authors (EIDOSLAB/AnatCL#1). Previously the fold embeddings were averaged, so both models' numbers change. Models can declare `folds` in model.yaml for this
- CCNP labels rebuilt from the corrected Reproducible Brain Charts participants table (ReproBrainChart/CCNP_BIDS#3); sex, age and BMI change for most subjects, so every model's CCNP numbers for those tasks change (#88, #123)
- Scoring: a label file change rescores only the datasets whose labels changed
- Zenodo archiving: every release gets a DOI; the concept DOI 10.5281/zenodo.25017163 is in the README badge and CITATION.cff, and v2.2.0 is 10.5281/zenodo.25017164
- Community: Discord invitation for model authors in the PR template, the new issue page and CONTRIBUTING
- Community: BrainFMBench Discord linked from the README, docs home and CONTRIBUTING
- Docs: experimental page comparing attentive probing with the linear probe for five models (not part of the leaderboard)
- Model: BrainDINO, with the extraction script reviewed by its authors (#125)
- Model: FOMO26 AMAES ResEnc-B, the FOMO26 challenge baseline pretrained on FOMO300K
- Models can declare `pretraining_overlap`, the benchmark datasets in their pretraining data; it is shown on the model's page and checked by the validator. CONTRIBUTING also lists the optional cluster fields
- Repository layout: figures in `figures/`, community files in `.github/`, SSH config in `cluster/ssh/` (#105)
- Models: nnFoundationViT, nnFoundationViT (tuned) and nnFoundationCNN (tuned), submitted by their authors. "(tuned)" marks readouts chosen after comparing options on BrainFMBench tasks; the plain nnFoundationViT uses a layer fixed in advance (#101)
- Dinov3D-neuro uses the input normalization from its training code, which changes its numbers (#86)
- Map of the institutions behind every model, from each model's paper, on the docs home page, the Models page and the README
- Experimental: attentive probing on frozen encoder tokens in `experimental/attentive_probing`, not part of the leaderboard (#100)
- 3D-Neuro-SimCLR, rigid and affine, now uses the reference preprocessing from the 3D-Neuro-SimCLR repo: fixed crop and standardization within the brain mask, confirmed with the 3D-Neuro-SimCLR authors. This changes both models' numbers (#68)
- Docs site at /docs: a catalog page for every model and dataset, the protocol, a submission quickstart and the release notes. Each model page and the leaderboard page offer a ready to paste LaTeX comparison table for the linear and random forest probes
- Citation: the MICCAI 2026 MedAGI paper replaces the bioRxiv preprint; it links to the MICCAI open access page until the Springer DOI is live
- Hugging Face Space lists every benchmarked model hosted on the Hub, so each model page links back to the leaderboard
- Models: Neuro-JEPA-B and Neuro-JEPA-L, submitted by their authors
- README: shorter first screen with five badges, a three line summary and the overview figure; the full tables stay in LEADERBOARD.md
- Overview heatmap: the best model in each row is boxed, every row shows its metric direction and number of subjects, and values get extra decimals when the best and runner up would otherwise print the same
- Releases are quarterly; suggestions through a new issue form
- Papers with Code page and paper links on the Hugging Face Space
- Overview column labels wrap so long model names never overlap (#84)
- SECURITY.md and ACCESSIBILITY.md
- Contributor docs, PR template and example submission list all five datasets, eight tasks and four preprocessing options; validation checks model folder names, datasets and tasks
- Citation DOIs for every source study in labels/README.md
- GitHub Actions updated to versions running on Node 24, clearing the Node 20 deprecation warning
- Leaderboard shows every model on its own preprocessing by default, so models submitted only with affine registration, such as Neuro-JEPA-B, appear in the default view and the README figures; a Registration sensitivity checkbox swaps the models we also ran on the other turboprep registration
- Overview columns are ordered only by rows where at least one model is clearly above chance, and the site opens on the linear probe, matching the README figure

## v2.2.0, 2026-11-11

- Datasets: BHRC (Brazilian High Risk Cohort, 542 subjects) and CCNP (Chinese Color Nest Project, 178 subjects) from Reproducible Brain Charts, subjects passing RBC T1w QC, with raw, turboprep, turboprep-affine and CAT12 inputs. BHRC is longitudinal: the first session passing QC is used, with labels from that session
- Tasks on the new datasets: sex, age, BMI and p factor regression
- FreeSurfer aparc and Schaefer 400 features for BHRC and CCNP from the RBC FreeSurfer outputs
- Tasks: internalizing and externalizing regression (RBC harmonized scores, MAE and R²) on all five datasets, and p factor regression on HBN and NKI, so it now runs on all five
- Task: handedness, left vs right, as classification (balanced accuracy and AUC) on PNC, HBN and NKI, the datasets with at least 50 left handed subjects
- Site and README: an overview heatmap of every model on every dataset and task, colored by improvement over chance relative to the best model in the row, with the best model and those within one seed SD of it boxed. It shows balanced accuracy and MAE by default; the site can switch it to AUC and R²
- Brain2Vec is now listed as NiChart-Brain2Vec at its authors' request, with a link to NiChart in the models table. Models can add an optional `project:` link
- Scoring runs one job per group of tasks instead of one job per model and dataset, and the leaderboard keeps the previous result for any job that fails or times out
- The leaderboard is mirrored as a Hugging Face Space, https://huggingface.co/spaces/epics-lab/BrainFMBench, updated with every rebuild

## v2.1.0, 2026-11-08

- Dataset: PNC from Reproducible Brain Charts, 1439 subjects passing RBC T1w QC, with raw, turboprep, turboprep-affine and CAT12 inputs
- Task: p factor zero vs nonzero on PNC (RBC harmonized p factor at its floor vs above it), reported with balanced accuracy and AUC. A task runs on a dataset only when `labels/<DS>.csv` has its column
- Labels: `labels/README.md` documents the RBC source, the CC BY-NC-SA 4.0 license of the label files, and the citations
- README: static figure restored (it broke with the third dataset), badges for datasets, preprocessing options, probes and version
- Task: p factor regression on PNC (RBC harmonized p factor), reported with MAE and R², next to the zero vs nonzero task
- Existing numbers unchanged except two linear probe sex AUC values that moved by 0.001 on the rescore (3D-Neuro-SimCLR affine on NKI, BrainIAC affine on HBN)

## v2.0.0, 2026-11-06

- Probe: added a linear probe alongside the RandomForest, on the same splits (5 seeds, 5 fold CV, held out test). Ridge for age and BMI, L2 logistic regression for sex, with alpha or C chosen by inner fivefold CV on the training data only
- Every model rescored on both probes; RandomForest numbers are unchanged
- Leaderboard: every task now shows all of its metrics, balanced accuracy and AUC for sex, MAE and R² for age and BMI. These were already computed and saved; only the display changed
- Site: a probe selector, and under the plot an affine registration checkbox (on by default) that only switches the turboprep models between turboprep-affine and rigid turboprep; AnatCL (CAT12), FreeSurfer and Brain2Vec (raw) do not change. Both drive the plot and the table

## v1.1.0, 2026-11-06

- Preprocessing: added `turboprep-affine`, turboprep with affine registration to MNI 1 mm
- Results: un-CNN, Dinov3D neuro, BrainIAC, SwinBrain and 3D Neuro SimCLR on `turboprep-affine`
- AnatCL, BrainIAC, SwinBrain and 3D Neuro SimCLR now ship their extraction code, the same logic that produced their existing features
- Preprocessing: `cat12` inputs staged on the cluster as `<subject_id>/mwp1.nii`
- No existing numbers changed

## v1.0.0, 2026-11-05

First versioned release.

- Datasets: NKI Rockland, 958 subjects, and HBN, 997 subjects; BMI has 956 and 961
- Tasks: sex classification, age regression, BMI regression
- Probe: RandomForest on standardized frozen features, 5 fold CV over 5 seeds plus a held out test set
- Preprocessing options: turboprep, and raw with an optional `preprocess.py`
- Models: AnatCL global, AnatCL local, Brain2Vec, BrainIAC, Dinov3D neuro, 3D Neuro SimCLR, SwinBrain, un-CNN, and the FreeSurfer aparc and Schaefer baselines

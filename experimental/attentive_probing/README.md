# Attentive probing

Experimental, not part of the leaderboard. Tracks issue #92.

Token based models (MAE, JEPA, DINO ViTs) are summarized by one vector in the main benchmark
(CLS token or token average). Attentive probing instead trains a small cross attention pooler
over all frozen tokens, as in V-JEPA. This folder tests whether that changes the picture,
using the exact BrainFMBench splits so results sit next to the linear and RF probes.

- `extract_tokens.py`: saves all encoder tokens per subject as one float16 memmap per dataset:
  Brain2Vec (4096 tokens x 768), Neuro-JEPA-B and -L (576 x 768 and 576 x 1024) and Dinov3D-neuro
  (`x_norm_patchtokens`). The Neuro-JEPA and Dinov3D inputs come from each model's own
  `models/<slug>/extract.py`, so the tokens match the leaderboard features.
- `attentive_probe.py`: trains `AttentiveClassifier` from Brain2Vec
  ([CBICA/Brain2Vec, attentive_probing branch](https://github.com/CBICA/Brain2Vec/tree/attentive_probing))
  with its default training setup, on the scorer's seeds, held-out test and 5-fold CV.
  The held-out test set is never used for model selection.
- `run_pilot.sbatch`, `sweep.sbatch`, `norm_sweep.sbatch`, `both_sweep.sbatch`, `depth2.sbatch`:
  the Brain2Vec runs. `extract_more.sbatch` then `probe_more.sbatch`: Neuro-JEPA and Dinov3D.
  Submit from the repo root.

Run the default setup with
`python experimental/attentive_probing/attentive_probe.py <tokens_dir> <dataset> <task> <out.json>`.
The default preset `bfb` is the `brain2vec` preset with lr 1e-4, tokens standardized per channel
(fit on training subjects only) and a class-balanced loss; `--no-normalize` and `--no-balanced`
turn those off. The `brain2vec` and `neurojepa` presets keep the original training setups.

Next: age and BMI. Results will be shared
once several models are covered.

Thanks to Spiros Maggioros for the Brain2Vec attentive pooler and advice on its setup.

Reference: attentive probing paper, arXiv 2506.10178.

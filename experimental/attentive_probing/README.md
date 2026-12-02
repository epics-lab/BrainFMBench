# Attentive probing (pilot)

Experimental, not part of the leaderboard. Tracks issue #92.

Token based models (MAE, JEPA, DINO ViTs) are summarized by one vector in the main benchmark
(CLS token or token average). Attentive probing instead trains a small cross attention pooler
over all frozen tokens, as in V-JEPA. This folder tests whether that changes the picture,
using the exact BrainFMBench splits so results sit next to the linear and RF probes.

- `extract_tokens.py`: saves all encoder tokens per subject as one float16 memmap per dataset.
  Currently Brain2Vec (4096 tokens x 768); other models plug in as one more function.
- `attentive_probe.py`: trains `AttentiveClassifier` from Brain2Vec
  ([CBICA/Brain2Vec, attentive_probing branch](https://github.com/CBICA/Brain2Vec/tree/attentive_probing))
  with its default training setup, on the scorer's seeds, held-out test and 5-fold CV.
  The held-out test set is never used for model selection.
- `run_pilot.sbatch`: Brain2Vec, sex, NKI and HBN on one GPU each.

Pilot plan: Brain2Vec sex first, then age and BMI, then Neuro-JEPA and Dinov3D
(`x_norm_patchtokens`). If attentive probing helps consistently, it could become a separate
leaderboard track; the main linear and RF probes stay unchanged.

Reference: attentive probing paper, arXiv 2506.10178.

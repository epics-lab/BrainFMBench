# Experimental: attentive probing

!!! warning "Not part of the leaderboard"
    These results test whether a learned attentive pooling over each model's tokens does better
    than the leaderboard's mean pooled features with a linear probe. They do not change any
    leaderboard score.

![Attentive probing next to the linear probe, sex, balanced accuracy](assets/fig/attentive_probing.png)

Balanced accuracy for sex on the held out test set, mean over the leaderboard's 5 seeds and splits,
with the standard deviation over seeds for the attentive probe. The best value in each row is boxed.

## Result

Across 5 models, attentive probing never clearly beats mean pooling with a linear probe. Most
differences are within one standard deviation. For nnFoundationViT it is clearly worse with the
shared setup below: a linear probe on the mean of the same tokens matches its leaderboard score,
so the gap comes from the attentive setup, not from the tokens.

## Setup

- **Probe:** the V-JEPA style attentive pooler from Brain2Vec, with one query attending over all
  tokens of a subject.
- **Training:** the same settings for every model, not tuned per model: depth 1, 8 heads, AdamW
  with learning rate 1e-4, 30 epochs, batch 8, tokens standardized per channel on the training
  subjects, and a class balanced loss.
- **Splits:** identical to the leaderboard, so the two probes are scored on the same subjects.
- **Tokens:** each model's final tokens on its leaderboard inputs, before the pooling its
  leaderboard features apply. nnFoundationViT's block 30 tokens are averaged in 2×2×2 cells over
  the brain to fit in memory, keeping the cells that hold brain in at least half of the subjects.

Code and scripts: [experimental/attentive_probing](https://github.com/epics-lab/BrainFMBench/tree/main/experimental/attentive_probing).

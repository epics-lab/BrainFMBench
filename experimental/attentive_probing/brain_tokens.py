"""Keep only the brain cells of pooled token grids (nnFoundationViT), and a sanity check.

nnfoundation-vit tokens are 12^3 = 1,728 cells per subject, each the mean of its brain tokens,
and zero where a cell holds no brain. After standardization those zeros become identical
non-zero tokens that the attentive probe has to learn to ignore. This keeps the cells that
hold brain in at least half of the subjects of the dataset, the same cells for everyone, so
each subject keeps one fixed set of tokens.

It also writes the mean over each subject's non-empty cells as a feature CSV, so the ordinary
linear probe can check that the stored tokens still carry the leaderboard signal:
  see brain_nnf.sbatch, which scores it with eval/scorer.py's score()

Usage: python brain_tokens.py <tokens_dir> <out_dir> <DATASET>
"""
import os
import sys
from pathlib import Path

import numpy as np


def main(tokens_dir, out_dir, dataset):
    os.makedirs(out_dir, exist_ok=True)
    tok = np.load(os.path.join(tokens_dir, f"{dataset}_tokens.npy"))  # [n, cells, dim] float16
    ids = Path(tokens_dir, f"{dataset}_ids.txt").read_text().split()
    filled = np.abs(tok).max(axis=2) > 0                               # [n, cells]
    keep = filled.mean(axis=0) >= 0.5
    print(f"[brain] {dataset}: keeping {keep.sum()} of {tok.shape[1]} cells; "
          f"{(~filled[:, keep]).mean():.1%} of kept cells are empty in a given subject", flush=True)
    np.save(os.path.join(out_dir, f"{dataset}_tokens.npy"), tok[:, keep])
    Path(out_dir, f"{dataset}_ids.txt").write_text("\n".join(ids) + "\n")

    f = filled[..., None]
    mean = (tok.astype(np.float32) * f).sum(axis=1) / np.maximum(f.sum(axis=1), 1)
    with open(os.path.join(out_dir, f"{dataset}_mean.csv"), "w") as fh:
        fh.write("subject_id," + ",".join(f"f{i}" for i in range(mean.shape[1])) + "\n")
        for sid, row in zip(ids, mean):
            fh.write(sid + "," + ",".join(f"{v:.7g}" for v in row) + "\n")
    print(f"[brain] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])

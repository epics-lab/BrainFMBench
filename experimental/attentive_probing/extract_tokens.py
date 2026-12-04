"""Save all encoder tokens per subject for attentive probing (pilot, not part of the leaderboard).

Writes, per dataset:
  <out_dir>/<DATASET>_tokens.npy   float16 memmap of shape [n_subjects, n_tokens, dim]
  <out_dir>/<DATASET>_ids.txt      one subject_id per line, same order

Usage:
  python extract_tokens.py brain2vec <scans_dir> <weights_dir> <out_dir> <DATASET>
For brain2vec, scans_dir holds the preprocessed Brain2Vec scans (<subject_id>.nii.gz),
i.e. the brain2vec_aligned_scans folder produced by models/brain2vec/preprocess.py.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch


def brain2vec_tokens(scans_dir, weights_dir, device):
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader
    from Brain2Vec.dataloader.loader import NiftiLoader
    from Brain2Vec.models.brain2vec import brain2vec_base_patch8_dec512d8b

    model = brain2vec_base_patch8_dec512d8b(img_size=128)
    model.load_state_dict(load_file(os.path.join(weights_dir, "brain2vec.safetensors"), device=device))
    model.to(device).eval()
    loader = DataLoader(NiftiLoader(mode="inference", in_dir=Path(scans_dir), augmentation=False),
                        batch_size=1, shuffle=False, num_workers=3)
    with torch.no_grad():
        for imgs, names in loader:
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                feats, _, _ = model.forward_encoder(imgs.to(device).float(), mask_ratio=0.0)
            for name, tok in zip(names, feats[:, 1:, :].half().cpu().numpy()):  # drop CLS
                yield (name[:-7] if name.endswith(".nii.gz") else name), tok


MODELS = {"brain2vec": brain2vec_tokens}


def main(model, scans_dir, weights_dir, out_dir, dataset):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    n = len([f for f in os.listdir(scans_dir) if f.endswith(".nii.gz")])
    mm, ids = None, []
    for i, (sid, tok) in enumerate(MODELS[model](scans_dir, weights_dir, device)):
        if mm is None:
            mm = np.lib.format.open_memmap(os.path.join(out_dir, f"{dataset}_tokens.npy"),
                                           mode="w+", dtype=np.float16, shape=(n,) + tok.shape)
            print(f"[tokens] {model}/{dataset}: {n} subjects x {tok.shape} on {device}", flush=True)
        mm[i] = tok
        ids.append(sid)
        if (i + 1) % 100 == 0:
            print(f"[tokens] {i + 1}/{n}", flush=True)
    if len(ids) != n:
        raise SystemExit(f"expected {n} scans, got {len(ids)}")
    mm.flush()
    Path(out_dir, f"{dataset}_ids.txt").write_text("\n".join(ids) + "\n")
    print(f"[tokens] wrote {n} subjects -> {out_dir}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])

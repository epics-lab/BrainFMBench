"""BrainDINO for BrainFMBench: mean CLS token over 128 axial slices, 768 dimensions.

BrainDINO is a ViT-B/16 in the DINOv3 format, continued-pretrained from DINOv3 on
2D axial brain MRI slices (https://github.com/mclwu22/BrainDINO). Loading and the
subject embedding follow the authors' README, and the authors reviewed this script
(https://github.com/epics-lab/BrainFMBench/pull/125). Weights: braindino_vitb16.pth,
MD5 9bcc5332eb9357ec9ef5181f2f21f7a7.

  1. skull-stripped volume, no registration or bias correction needed
  2. clip the volume to the 1st and 99th percentiles of the nonzero voxels, then
     z-score it; after clipping the background sits at the 1st percentile and counts
     in the mean and SD, as in every result of the BrainDINO paper
  3. third voxel axis as the axial axis, resample to 128 slices (trilinear),
     resize each slice to 224 x 224 (bilinear)
  4. repeat to 3 channels, take x_norm_clstoken per slice (bfloat16 autocast on GPU)
  5. average the 128 CLS tokens

turboprep-affine is skull-stripped and available for every dataset. Its
normalized.nii.gz is z-scored with background near -60, so the brain is shifted
to > 0 and everything outside mask.nii.gz is set to 0 before step 2. Clipping and
z-scoring are invariant to that shift, so the result matches a skull-stripped image.

Model code comes from https://github.com/facebookresearch/dinov3 at commit 6876159,
cloned on the cluster at DINOV3_SRC. It needs only torch and numpy.
"""
import os
import sys
import glob

import numpy as np
import torch
import torch.nn.functional as F

DINOV3_SRC = os.environ.get(
    "DINOV3_SRC", "/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/dinov3_git")
CKPT = "braindino_vitb16.pth"
EMBED_DIM = 768
N_SLICES = 128
SIZE = 224
SEED = 0


def load_model(weights_dir, device):
    sys.path.insert(0, DINOV3_SRC)
    from dinov3.models.vision_transformer import vit_base

    model = vit_base(layerscale_init=1e-5, n_storage_tokens=4, qkv_bias=False, mask_k_bias=True)
    model.init_weights()
    sd = torch.load(os.path.join(weights_dir, CKPT), map_location="cpu", weights_only=True)
    sd = sd.get("teacher", sd.get("model", sd))
    sd = {k.replace("backbone.", ""): v for k, v in sd.items()
          if "dino_head" not in k and "ibot" not in k and not k.startswith("head.")}
    res = model.load_state_dict(sd, strict=False)
    print(f"[braindino] load_state_dict: {res}", flush=True)
    if res.missing_keys:
        raise RuntimeError(f"[braindino] missing keys in {CKPT}: {res.missing_keys}")
    return model.to(device).eval()


def load_volume(path):
    """turboprep-affine normalized.nii.gz -> skull-stripped volume, brain > 0, background 0."""
    import nibabel as nib
    v = nib.load(path).get_fdata(dtype=np.float32)
    m = nib.load(os.path.join(os.path.dirname(path), "mask.nii.gz")).get_fdata() > 0
    v = np.nan_to_num(v)
    v = v - v[m].min() + 1e-3
    v[~m] = 0.0
    return v


def subject_embedding(v, model, device):
    """Authors' recipe on a skull-stripped volume, as in their README."""
    v = np.transpose(v, (2, 0, 1))                                   # (axial, H, W)
    nz = v[v > 0]
    v = np.clip(v, np.percentile(nz, 1), np.percentile(nz, 99))
    nz = v[v > 0]
    v = (v - nz.mean()) / max(nz.std(), 1e-6)
    t = torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(N_SLICES, v.shape[1], v.shape[2]),
                      mode="trilinear", align_corners=False)[0, 0]
    t = F.interpolate(t[None], size=(SIZE, SIZE), mode="bilinear",
                      align_corners=False)[0]                        # (128, 224, 224)
    x = t[:, None].repeat(1, 3, 1, 1).to(device)
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16,
                                         enabled=x.device.type == "cuda"):
        cls = model.forward_features(x)["x_norm_clstoken"]
    return cls.float().mean(0).cpu().numpy()                         # (768,)


def extract(input_dir, output_csv, weights_dir):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(weights_dir, device)
    paths = sorted(glob.glob(os.path.join(input_dir, "*", "normalized.nii.gz")))
    print(f"[braindino] {len(paths)} subjects in {input_dir} on {device}", flush=True)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w") as f:
        f.write("subject_id," + ",".join(f"f{i}" for i in range(EMBED_DIM)) + "\n")
        for i, p in enumerate(paths):
            feat = subject_embedding(load_volume(p), model, device)
            f.write(os.path.basename(os.path.dirname(p)) + "," +
                    ",".join(f"{x:.7g}" for x in feat) + "\n")
            if (i + 1) % 50 == 0:
                print(f"[braindino] {i + 1}/{len(paths)}", flush=True)
    print(f"[braindino] wrote {len(paths)} x {EMBED_DIM} -> {output_csv}", flush=True)

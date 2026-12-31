"""3D-BrainFound for BrainFMBench: mean of the final layer tokens, 720 dimensions.

3D-BrainFound (https://github.com/Moona-Mazher/BrainFound) is a 3D ViT pretrained with
DINOv2. The encoder below is rebuilt from timm's EVA blocks and returns what the authors'
load_pretrained(...).forward_pooled(x) returns at commit 26f5cf8. The input follows their
preprocess.py (https://huggingface.co/Moonaucl/3D-BrainFound) at its default size:

  1. skull-stripped volume at 1 mm, axes in (z, y, x) order
  2. crop to the bounding box of the brain, z-score over the whole box, background included
  3. pad with zeros to 192 x 192 x 160, no resizing

The normalized.nii.gz of turboprep-affine is z-scored with background near -60. Subtracting
the background value first gives back a skull-stripped image with background 0.
"""
import glob
import os

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import RotaryEmbeddingCat
from timm.models.eva import EvaBlock

CKPT = "brainfound_vit3d_medium_best.pth"
DIM, DEPTH, HEADS, PATCH = 720, 16, 10, 8
REF_GRID = (20, 20, 20)
SIZE = (192, 192, 160)
GRID = tuple(s // PATCH for s in SIZE)


class BrainFound3D(nn.Module):
    """Module names match the checkpoint, so it loads with strict=True."""

    def __init__(self):
        super().__init__()
        self.down_projection = nn.ModuleDict({"proj": nn.Conv3d(1, DIM, PATCH, PATCH)})
        self.eva = nn.Module()
        self.eva.pos_embed = nn.Parameter(torch.zeros(1, int(np.prod(REF_GRID)), DIM))
        self.eva.blocks = nn.ModuleList([
            EvaBlock(DIM, HEADS, qkv_bias=True, qkv_fused=False, mlp_ratio=8 / 3, swiglu_mlp=True, scale_mlp=True,
                     scale_attn_inner=True, init_values=0.1, num_prefix_tokens=0, norm_layer=nn.LayerNorm)
            for _ in range(DEPTH)])
        self.eva.norm = nn.LayerNorm(DIM)
        self.rope = RotaryEmbeddingCat(DIM // HEADS * 2 // 3, in_pixels=False, feat_shape=GRID, ref_feat_shape=REF_GRID)

    def forward(self, x):
        pos = self.eva.pos_embed.transpose(1, 2).unflatten(2, REF_GRID)
        pos = F.interpolate(pos, size=GRID, mode="trilinear", align_corners=False)
        x = self.down_projection["proj"](x).transpose(2, 3)  # the authors flatten tokens in (y, z, x) order
        x = x.flatten(2).transpose(1, 2) + pos.flatten(2).transpose(1, 2)
        rope = self.rope.get_embed()
        for block in self.eva.blocks:
            x = block(x, rope=rope)
        return self.eva.norm(x).mean(1)


def pad_or_crop(arr):
    out = np.zeros(SIZE, dtype=np.float32)
    src, dst = [], []
    for n, size in zip(arr.shape, SIZE):
        keep, lo, pad = min(n, size), max(n - size, 0) // 2, max(size - n, 0) // 2
        src.append(slice(lo, lo + keep))
        dst.append(slice(pad, pad + keep))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def load_subject(folder):
    img = nib.as_closest_canonical(nib.load(os.path.join(folder, "normalized.nii.gz"))).get_fdata(dtype=np.float32)
    mask = nib.as_closest_canonical(nib.load(os.path.join(folder, "mask.nii.gz"))).get_fdata() > 0.5
    img = np.where(mask, img - np.median(img[~mask]), 0).transpose(2, 1, 0)
    img = img[tuple(slice(i.min(), i.max() + 1) for i in np.nonzero(img))]
    img = (img - img.mean()) / max(img.std(), 1e-8)
    return torch.from_numpy(pad_or_crop(img))


@torch.inference_mode()
def extract(input_dir, output_csv, weights_dir):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BrainFound3D()
    model.load_state_dict(torch.load(os.path.join(weights_dir, CKPT), map_location="cpu", weights_only=True))
    model.eval().to(device)

    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(input_dir, "*", "normalized.nii.gz")))
    print(f"[brainfound3d] {len(folders)} subjects, device {device}", flush=True)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w") as f:
        f.write("subject_id," + ",".join(f"f{i}" for i in range(DIM)) + "\n")
        for j, folder in enumerate(folders, 1):
            feat = model(load_subject(folder)[None, None].to(device))[0].cpu().numpy()
            f.write(os.path.basename(folder) + "," + ",".join(f"{v:.7g}" for v in feat) + "\n")
            if j % 50 == 0 or j == len(folders):
                print(f"[brainfound3d] {j}/{len(folders)}", flush=True)
    print(f"[brainfound3d] wrote {len(folders)} x {DIM} -> {output_csv}", flush=True)

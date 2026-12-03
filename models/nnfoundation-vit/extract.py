"""nnFoundationViT for BrainFMBench.

The MAE-pretrained Primus encoder is applied to the whole input volume. Feature (1,056 dims): the output of encoder
block 30 of 40, averaged over the tokens that overlap the brain mask.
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

SIZE, PATCH, DIM, HEADS = 192, 8, 1056, 16
GRID = (SIZE // PATCH,) * 3
BLOCK = 30


class NNFoundationViTEncoder(nn.Module):
    def __init__(self, depth=BLOCK):
        super().__init__()
        self.patch_embed = nn.Conv3d(1, DIM, PATCH, PATCH)
        self.pos_embed = nn.Parameter(torch.zeros(1, int(np.prod(GRID)), DIM))
        self.rope = RotaryEmbeddingCat(DIM // HEADS * 2 // 3, in_pixels=False, feat_shape=GRID, ref_feat_shape=GRID)
        self.blocks = nn.ModuleList([
            EvaBlock(DIM, HEADS, qkv_bias=True, qkv_fused=False, mlp_ratio=8 / 3, swiglu_mlp=True, scale_mlp=True,
                     scale_attn_inner=True, init_values=0.1, num_prefix_tokens=0, norm_layer=nn.LayerNorm)
            for _ in range(depth)])

    def load_checkpoint(self, path):
        sd = torch.load(path, map_location='cpu', weights_only=True)['network_weights']
        own = {'patch_embed.' + k[len('down_projection.proj.'):]: v for k, v in sd.items()
               if k.startswith('down_projection.proj.')}
        own['pos_embed'] = sd['eva.pos_embed']
        own.update({k[len('eva.'):]: v for k, v in sd.items()
                    if k.startswith('eva.blocks.') and int(k.split('.')[2]) < len(self.blocks)})
        self.load_state_dict(own)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        rope = self.rope.get_embed()
        for block in self.blocks:
            x = block(x, rope=rope)
        return x


def crop_around(arr, center):
    out = np.zeros((SIZE,) * 3, dtype=arr.dtype)
    src, dst = [], []
    for c, n in zip(center, arr.shape):
        lo = int(round(c)) - SIZE // 2
        s0, s1 = max(lo, 0), min(lo + SIZE, n)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s1 - lo))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def load_subject(folder):
    img = nib.as_closest_canonical(nib.load(os.path.join(folder, 'normalized.nii.gz'))).get_fdata(dtype=np.float32)
    mask = nib.as_closest_canonical(nib.load(os.path.join(folder, 'mask.nii.gz'))).get_fdata() > 0.5
    center = np.argwhere(mask).mean(0)
    img, mask = crop_around(img, center), crop_around(mask, center)
    img = (img - img.mean()) / max(img.std(), 1e-8)
    return torch.from_numpy(img), torch.from_numpy(mask.astype(np.float32))


@torch.inference_mode()
def embed(model, img, mask):
    brain = F.max_pool3d(mask[None, None], PATCH).flatten() > 0  # tokens that overlap the brain
    tokens = model(img[None, None])[0].float()
    return tokens[brain].mean(0).cpu().numpy()


def extract(input_dir, output_csv, weights_dir):
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = device == 'cuda' and torch.cuda.is_bf16_supported()
    model = NNFoundationViTEncoder()
    model.load_checkpoint(os.path.join(weights_dir, 'checkpoint_final.pth'))
    model.eval().to(device)

    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(input_dir, '*', 'normalized.nii.gz')))
    print(f'[nnFoundationViT] {len(folders)} subjects, device {device}', flush=True)
    rows = []
    for j, folder in enumerate(folders):
        img, mask = load_subject(folder)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=amp):
            rows.append(embed(model, img.to(device), mask.to(device)))
        if j % 100 == 0:
            print(f'[nnFoundationViT] {j}/{len(folders)}', flush=True)

    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    with open(output_csv, 'w') as f:
        f.write('subject_id,' + ','.join(f'f{i}' for i in range(len(rows[0]))) + '\n')
        for folder, row in zip(folders, rows):
            f.write(os.path.basename(folder) + ',' + ','.join(f'{v:.7g}' for v in row) + '\n')
    print(f'[nnFoundationViT] wrote {len(rows)} x {len(rows[0])} -> {output_csv}', flush=True)

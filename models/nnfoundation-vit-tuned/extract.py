"""nnFoundationViT for BrainFMBench.

The MAE-pretrained Primus encoder is applied as in its masked pretraining: only tokens that overlap the brain mask
enter the encoder. Features (14,784 dims):
  * mean and standard deviation over tokens of encoder blocks 32, 36 and 40 (3 x 2,112),
  * the output of the second MAE decoder block (background positions filled with the mask token),
    averaged within the 8 octants of the volume, weighted by the brain fraction of each token (8 x 1,056).
Each of the four parts is L2-normalised.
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
ENCODER_DEPTH, DECODER_DEPTH = 40, 8
ENCODER_BLOCKS = (32, 36, 40)
DECODER_BLOCK = 2


class Eva(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, int(np.prod(GRID)), DIM))
        self.rope = RotaryEmbeddingCat(DIM // HEADS * 2 // 3, in_pixels=False, feat_shape=GRID, ref_feat_shape=GRID)
        self.blocks = nn.ModuleList([
            EvaBlock(DIM, HEADS, qkv_bias=True, qkv_fused=False, mlp_ratio=8 / 3, swiglu_mlp=True, scale_mlp=True,
                     scale_attn_inner=True, init_values=0.1, num_prefix_tokens=0, norm_layer=nn.LayerNorm)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(DIM)


class NNFoundationViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv3d(1, DIM, PATCH, PATCH)
        self.encoder = Eva(ENCODER_DEPTH)
        self.decoder = Eva(DECODER_DEPTH)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DIM))

    def load_checkpoint(self, path):
        sd = torch.load(path, map_location='cpu', weights_only=True)['network_weights']
        part = lambda prefix: {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        self.patch_embed.load_state_dict(part('down_projection.proj.'))
        self.encoder.load_state_dict(part('eva.'))
        self.decoder.load_state_dict(part('decoder.'))
        self.mask_token.data.copy_(sd['mask_token'])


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


def l2(v):
    return v / v.norm().clamp(min=1e-12)


def octant_means(tokens, weights):
    """tokens [V, C], weights [V] (brain fraction) on the token grid -> [8, C]"""
    w = weights.reshape(GRID)
    half = [g // 2 for g in GRID]
    out = []
    for i in range(8):
        sel = torch.zeros_like(w)
        sel[tuple(slice(0, half[a]) if (i >> a) & 1 == 0 else slice(half[a], None) for a in range(3))] = 1
        wi = (sel * w).flatten()
        out.append((wi @ tokens) / wi.sum().clamp(min=1e-6))
    return torch.stack(out)


@torch.inference_mode()
def embed(model, img, mask):
    brain = F.avg_pool3d(mask[None, None], PATCH).flatten()  # brain fraction per token
    keep = brain > 0
    rope = model.encoder.rope.get_embed()

    x = model.patch_embed(img[None, None]).flatten(2).transpose(1, 2) + model.encoder.pos_embed
    x, x_rope = x[:, keep], rope[keep]
    feats = []
    for i, block in enumerate(model.encoder.blocks, 1):
        x = block(x, rope=x_rope)
        if i in ENCODER_BLOCKS:
            t = (model.encoder.norm(x) if i == ENCODER_DEPTH else x)[0].float()
            feats.append(l2(torch.cat([t.mean(0), t.std(0)])))

    y = model.mask_token.to(x.dtype).expand(1, keep.numel(), DIM).clone()
    y[:, keep] = model.encoder.norm(x)
    y = y + model.decoder.pos_embed
    for block in model.decoder.blocks[:DECODER_BLOCK]:
        y = block(y, rope=rope)
    feats.append(l2(octant_means(y[0].float(), brain).flatten()))
    return torch.cat(feats).cpu().numpy()


def extract(input_dir, output_csv, weights_dir):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = device == 'cuda' and torch.cuda.is_bf16_supported()
    model = NNFoundationViT()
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

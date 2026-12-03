"""nnFoundationCNN for BrainFMBench.

Frozen ResEnc-L encoder of nnFoundationCNN. Features (3,584 dims): the outputs of encoder stages 2, 3 and 4
(64, 128 and 256 channels at 96^3, 48^3 and 24^3) averaged over the brain within each of the 8 octants of the volume.
"""
import glob
import os

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 192
CHANNELS = (32, 64, 128, 256)
BLOCKS = (1, 3, 4, 6)
STRIDES = (1, 2, 2, 2)
FEATURE_STAGES = (1, 2, 3)  # 0-based: stages 2, 3 and 4


class ConvNorm(nn.Module):
    def __init__(self, cin, cout, kernel, stride=1, act=True, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, kernel, stride, padding=kernel // 2, bias=bias)
        self.norm = nn.InstanceNorm3d(cout, eps=1e-5, affine=True)
        self.act = act

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.leaky_relu(x, 0.01) if self.act else x


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = ConvNorm(cin, cout, 3, stride)
        self.conv2 = ConvNorm(cout, cout, 3, act=False)
        skip = ([nn.AvgPool3d(stride, stride)] if stride > 1 else []) + \
               ([ConvNorm(cin, cout, 1, act=False, bias=False)] if cin != cout else [])
        self.skip = nn.Sequential(*skip)

    def forward(self, x):
        return F.leaky_relu(self.conv2(self.conv1(x)) + self.skip(x), 0.01)


class NNFoundationCNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = ConvNorm(1, CHANNELS[0], 3)
        stages, cin = [], CHANNELS[0]
        for cout, n, stride in zip(CHANNELS, BLOCKS, STRIDES):
            stages.append(nn.Sequential(*[ResBlock(cin if b == 0 else cout, cout, stride if b == 0 else 1)
                                          for b in range(n)]))
            cin = cout
        self.stages = nn.ModuleList(stages)

    def load_checkpoint(self, path):
        sd = torch.load(path, map_location='cpu', weights_only=True)['network_weights']
        own = {}
        for k, v in sd.items():
            if not k.startswith('encoder.') or 'all_modules' in k:
                continue
            k = k[len('encoder.'):].replace('stem.convs.0.', 'stem.').replace('.blocks.', '.')
            if k.startswith('stages.') and int(k.split('.')[1]) >= len(CHANNELS):
                continue
            own[k] = v
        self.load_state_dict(own)

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return outs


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


def octant_means(fmap, mask):
    """fmap [C, D, H, W], mask [D0, H0, W0] -> brain-weighted mean per octant, [8 * C]"""
    w = F.adaptive_avg_pool3d(mask[None, None], fmap.shape[1:])[0, 0]  # brain fraction per voxel
    half = [s // 2 for s in w.shape]
    out = []
    for i in range(8):
        sel = torch.zeros_like(w)
        sel[tuple(slice(0, half[a]) if (i >> a) & 1 == 0 else slice(half[a], None) for a in range(3))] = 1
        wi = (sel * w).flatten()
        out.append((fmap.flatten(1) @ wi) / wi.sum().clamp(min=1e-6))
    return torch.stack(out).flatten()


@torch.inference_mode()
def embed(model, img, mask):
    outs = model(img[None, None])
    return torch.cat([octant_means(outs[s][0], mask) for s in FEATURE_STAGES]).cpu().numpy()


def extract(input_dir, output_csv, weights_dir):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = NNFoundationCNNEncoder()
    model.load_checkpoint(os.path.join(weights_dir, 'checkpoint_final.pth'))
    model.eval().to(device)

    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(input_dir, '*', 'normalized.nii.gz')))
    print(f'[nnFoundationCNN] {len(folders)} subjects, device {device}', flush=True)
    rows = []
    for j, folder in enumerate(folders):
        img, mask = load_subject(folder)
        rows.append(embed(model, img.to(device), mask.to(device)))
        if j % 100 == 0:
            print(f'[nnFoundationCNN] {j}/{len(folders)}', flush=True)

    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    with open(output_csv, 'w') as f:
        f.write('subject_id,' + ','.join(f'f{i}' for i in range(len(rows[0]))) + '\n')
        for folder, row in zip(folders, rows):
            f.write(os.path.basename(folder) + ',' + ','.join(f'{v:.7g}' for v in row) + '\n')
    print(f'[nnFoundationCNN] wrote {len(rows)} x {len(rows[0])} -> {output_csv}', flush=True)

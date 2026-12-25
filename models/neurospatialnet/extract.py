"""NeuroSpatialNet (SpatialNCE) for BrainFMBench: per-anchor PCA readout, 208 anchors x 32 = 6656 dimensions.

Self-contained: the 2D ResNet-18 encoder is rebuilt here from plain torch, so no clone of the training
repository is needed and it runs in the shared evaluation environment (torch, nibabel, numpy).

Per subject (turboprep-affine, 1 mm MNI grid, 193 x 229 x 193):
  1. reorient to RAS+, z-score inside mask.nii.gz, background set to 0 (as in pretraining)
  2. at each of the 208 fixed MNI anchors of anchors_mni.csv (128 cortical + 80 deep, mm, RAS) cut one
     64 x 64 patch per plane (axial, coronal, sagittal)                                 [208 * 3, 1, 64, 64]
  3. frozen encoder -> global average pool                                              [208, 3, 512]
  4. average the three planes of each anchor                                            [208, 512]
  5. project each anchor onto its own top 32 PCA directions (pca_concat.npz, fitted on 300 OpenMind
     training subjects, no benchmark subject, no label) and concatenate over anchors    [208 * 32 = 6656]

Every subject gets the same anchors, so feature block a always describes the same template location.

weights.txt provides encoder.pt (encoder state dict, SpatialNCE ss12 rot8 epoch 24) and pca_concat.npz
(mean [208, 512], components [208, 32, 512]). anchors_mni.csv is staged next to this file.
"""
import csv
import glob
import os

import nibabel as nib
import numpy as np
import torch
from torch import nn

PATCH = 64
VIEWS = ("axial", "coronal", "sagittal")
BATCH = 256
SEED = 0
EPS = 1e-6
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- encoder

class ConvBN(nn.Module):
    """Conv (no bias) + BatchNorm. 3x3 'same' padding: symmetric at stride 1, (1, 0) per axis at stride 2."""

    def __init__(self, cin, cout, kernel, stride):
        super().__init__()
        conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=(kernel // 2 if stride == 1 else 0), bias=False)
        if kernel == 3 and stride == 2:
            self.conv = nn.Sequential()                 # keys: conv.pad (no params), conv.conv.weight
            self.conv.add_module("pad", nn.ZeroPad2d((1, 0, 1, 0)))
            self.conv.add_module("conv", conv)
        else:
            self.conv = conv
        self.norm = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.norm(self.conv(x))


class Downsample(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = ConvBN(cin, cout, 1, stride)

    def forward(self, x):
        return self.conv(x)


class Block(nn.Module):
    """ResNet basic block: conv-bn-relu, conv-bn, + identity (1x1 conv-bn if shape changes), relu."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv_0 = ConvBN(cin, cout, 3, stride)
        self.conv_1 = ConvBN(cout, cout, 3, 1)
        self.downsample = Downsample(cin, cout, stride) if (stride != 1 or cin != cout) else None

    def forward(self, x):
        out = self.conv_1(torch.relu(self.conv_0(x)))
        identity = self.downsample(x) if self.downsample is not None else x
        return torch.relu(out + identity)


class Encoder(nn.Module):
    """ResNet-18 without stem: 4 stages x 2 blocks, channels 64-128-256-512, strides 1-2-2-2, 1 input channel."""

    def __init__(self):
        super().__init__()
        cin = 1
        for stage, (cout, stride) in enumerate(zip((64, 128, 256, 512), (1, 2, 2, 2)), start=1):
            for block in (1, 2):
                self.add_module(f"conv_{stage}_{block}", Block(cin, cout, stride if block == 1 else 1))
                cin = cout

    def forward(self, x):
        for module in self.children():
            x = module(x)
        return x.mean(dim=(2, 3))                       # [N, 512]


def load_encoder(weights_dir, device):
    model = Encoder()
    state = torch.load(os.path.join(weights_dir, "encoder.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


# ---------------------------------------------------------------- input

def load_anchors():
    rows = [line for line in open(os.path.join(HERE, "anchors_mni.csv")) if line.strip() and not line.startswith("#")]
    reader = csv.DictReader(rows)
    return np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in reader], dtype=np.float64)   # [A, 3]


def load_canonical(path):
    image = nib.as_closest_canonical(nib.load(path))
    data = np.nan_to_num(np.asarray(image.get_fdata(dtype=np.float64), dtype=np.float32), nan=0.0)
    return data, image.affine


def subject_patches(subject_dir, anchors):
    """z-scored volume -> patches [A * V, 1, P, P], anchor-major (row a * V + v)."""
    volume, affine = load_canonical(os.path.join(subject_dir, "normalized.nii.gz"))
    brain = load_canonical(os.path.join(subject_dir, "mask.nii.gz"))[0] > 0.5
    values = volume[brain]
    if values.size == 0 or values.std() < 1e-8:
        raise ValueError("empty or constant brain mask")
    volume = volume.copy()
    volume[brain] = (values - values.mean()) / (values.std() + EPS)
    volume[~brain] = 0.0

    voxels = np.rint(nib.affines.apply_affine(np.linalg.inv(affine), anchors)).astype(np.int64)
    if ((voxels < 0) | (voxels >= np.asarray(volume.shape))).any():
        raise ValueError(f"anchors fall outside the {volume.shape} volume: not on the 1 mm MNI grid?")

    h = PATCH // 2
    padded = np.pad(volume, h)                          # voxel c -> c + h; zero overhang
    patches = np.empty((len(voxels), len(VIEWS), PATCH, PATCH), dtype=np.float32)
    for a, (i, j, k) in enumerate(voxels + h):
        patches[a, 0] = padded[i - h:i + h, j - h:j + h, k]     # axial    [x, y]
        patches[a, 1] = padded[i - h:i + h, j, k - h:k + h]     # coronal  [x, z]
        patches[a, 2] = padded[i, j - h:j + h, k - h:k + h]     # sagittal [y, z]
    return torch.from_numpy(patches.reshape(-1, 1, PATCH, PATCH))


# ---------------------------------------------------------------- extraction

@torch.no_grad()
def embed(model, patches, pca, device):
    feats = torch.cat([model(patches[s:s + BATCH].to(device)).double().cpu()
                       for s in range(0, patches.shape[0], BATCH)])              # [A * V, 512]
    feats = feats.reshape(-1, len(VIEWS), feats.shape[-1]).mean(1).numpy()        # [A, 512]
    scores = np.einsum("akf,af->ak", pca["components"], feats - pca["mean"])     # [A, 32]
    return scores.reshape(-1).astype(np.float32)


def extract(input_dir, output_csv, weights_dir):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_encoder(weights_dir, device)
    pca = dict(np.load(os.path.join(weights_dir, "pca_concat.npz")))
    anchors = load_anchors()
    if pca["mean"].shape[0] != len(anchors):
        raise ValueError(f"pca_concat.npz has {pca['mean'].shape[0]} anchors, anchors_mni.csv {len(anchors)}")
    dim = pca["components"].shape[0] * pca["components"].shape[1]

    paths = sorted(glob.glob(os.path.join(input_dir, "*", "normalized.nii.gz")))
    print(f"[neurospatialnet] {len(paths)} subjects in {input_dir} on {device}, {dim} features", flush=True)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    written = 0
    with open(output_csv, "w") as f:
        f.write("subject_id," + ",".join(f"f{i}" for i in range(dim)) + "\n")
        for n, path in enumerate(paths, start=1):
            subject_dir = os.path.dirname(path)
            subject_id = os.path.basename(subject_dir)
            try:
                feat = embed(model, subject_patches(subject_dir, anchors), pca, device)
            except (ValueError, FileNotFoundError) as error:
                print(f"[neurospatialnet] skipped {subject_id}: {error}", flush=True)
                continue
            f.write(subject_id + "," + ",".join(f"{v:.7g}" for v in feat) + "\n")
            written += 1
            if n % 50 == 0:
                print(f"[neurospatialnet] {n}/{len(paths)}", flush=True)
    print(f"[neurospatialnet] wrote {written} x {dim} -> {output_csv}", flush=True)

"""Frozen BrainAxL-B features from BrainFMBench's rigid Turboprep T1w scans."""

import csv
from hashlib import file_digest
from itertools import islice, product
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from asparagus.modules.networks.brainaxl import BrainAxL, BrainAxLEncoder
from safetensors.torch import load_file


EMBED_DIM = 1024
PATCH_SIZE = 64
STRIDE = 32
WEIGHTS_SHA256 = "ea93da25ab715ea1693956c0539723ae0ea98d460e2394778c3d6254e247913e"


def load_model(weights_dir, device):
    path = Path(weights_dir) / "model.safetensors"
    with path.open("rb") as checkpoint:
        if file_digest(checkpoint, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    state = load_file(str(path), device="cpu")
    prefix = "model.encoder." if any(k.startswith("model.encoder.") for k in state) else "encoder."
    encoder = BrainAxLEncoder(input_channels=1)
    encoder.load_state_dict(
        {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)},
        strict=True,
    )
    projector = torch.nn.Sequential(
        torch.nn.LayerNorm(2480), torch.nn.Linear(2480, 512, bias=False)
    )
    projector.load_state_dict(
        {key.removeprefix("semantic_projector."): value for key, value in state.items()
         if key.startswith("semantic_projector.")},
        strict=True,
    )
    return (
        encoder.requires_grad_(False).eval().to(device),
        projector.requires_grad_(False).eval().to(device),
    )


def prepare_input(path):
    volume = nib.load(path).get_fdata(dtype=np.float32)
    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError(f"Expected a finite 3D T1w volume: {path}")

    tensor = torch.from_numpy(np.ascontiguousarray(volume))
    voxels = tensor[tensor != 0]
    if voxels.numel() == 0:
        voxels = tensor.flatten()
    return (tensor - voxels.mean()) / voxels.std(unbiased=False).clamp_min(1e-8)


def iter_patches(volume):
    padding = []
    for size in reversed(volume.shape):
        deficit = max(0, PATCH_SIZE - size)
        padding.extend((deficit // 2, deficit - deficit // 2))
    volume = F.pad(volume, padding)
    starts = []
    for size in volume.shape:
        last = size - PATCH_SIZE
        axis = list(range(0, last, STRIDE)) + [last]
        starts.append(axis)
    for x, y, z in product(*starts):
        yield volume[x:x + PATCH_SIZE, y:y + PATCH_SIZE, z:z + PATCH_SIZE]


def embed_scan(volume, encoder, projector, device):
    patches = iter_patches(volume)
    batch_size = 8 if device.type == "cuda" else 1
    features = []
    while batch := list(islice(patches, batch_size)):
        batch = torch.stack(batch)[:, None].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            pooled = BrainAxL.pool_multiscale(encoder(batch))
            features.append(projector(pooled.float()).float().cpu())
    features = torch.cat(features, dim=0)
    return torch.cat((features.mean(dim=0), features.amax(dim=0)))


@torch.inference_mode()
def extract(input_dir, output_csv, weights_dir):
    scans = sorted(Path(input_dir).glob("*/normalized.nii.gz"))
    if not scans:
        raise FileNotFoundError(f"No subject directories containing normalized.nii.gz under {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, projector = load_model(weights_dir, device)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output_path.parent, delete=False
    ) as partial:
        partial_path = Path(partial.name)
        try:
            writer = csv.writer(partial)
            writer.writerow(["subject_id", *(f"f{i}" for i in range(EMBED_DIM))])
            for scan in scans:
                features = embed_scan(prepare_input(scan), encoder, projector, device)
                if features.shape != (EMBED_DIM,) or not torch.isfinite(features).all():
                    raise RuntimeError(f"Invalid BrainAxL-B embedding for {scan.parent.name}")
                writer.writerow([scan.parent.name, *features.tolist()])
            partial.close()
            partial_path.replace(output_path)
        finally:
            partial.close()
            partial_path.unlink(missing_ok=True)

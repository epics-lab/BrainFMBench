"""Frozen ANCHOR student embeddings for skull-stripped TurboPrep T1w scans."""

import csv
from pathlib import Path

import numpy as np
import torch
from monai import transforms as T
from monai.networks.nets.swin_unetr import PatchMerging, SwinTransformer


class AnchorPatchMerging(PatchMerging):
    """Match the released encoder's patch order, including repeated offsets."""

    def forward(self, x):
        # https://github.com/khu-aims/ANCHOR/blob/a907bf8/swin_unetr.py#L469
        # All four stages have even spatial dimensions for the fixed 128^3 input.
        offsets = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                   (1, 0, 1), (0, 1, 0), (0, 0, 1), (1, 1, 1))
        patches = [x[:, i::2, j::2, k::2, :] for i, j, k in offsets]
        return self.reduction(self.norm(torch.cat(patches, dim=-1)))


def _load_encoder(weights_dir, device):
    path = Path(weights_dir) / "checkpoint0020.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Stage the gated khu-aims/ANCHOR checkpoint at {path}")
    student = torch.load(path, map_location="cpu", weights_only=True)["model"]
    encoder = SwinTransformer(
        in_chans=1, embed_dim=48, window_size=(7, 7, 7), patch_size=(2, 2, 2),
        depths=(2, 2, 18, 2), num_heads=(3, 6, 12, 24), drop_path_rate=0.1,
        downsample=AnchorPatchMerging, spatial_dims=3,
    )
    prefix = "SwinViT."
    state = {k.removeprefix("module."): v for k, v in student.items()}
    encoder.load_state_dict({k[len(prefix):]: v for k, v in state.items()
                             if k.startswith(prefix)}, strict=True)
    return encoder.requires_grad_(False).eval().to(device)


def _prepare(path, transform):
    image = T.LoadImage(image_only=True, ensure_channel_first=True)(str(path))
    if image.ndim != 4 or image.shape[0] != 1 or not torch.isfinite(image).all():
        raise ValueError(f"Expected a finite, single-channel T1w scan at {path}")
    # Restore a zero background before cropping intensity-normalized scans.
    mask_path = path.with_name("mask.nii.gz")
    if image.min() < 0:
        image = image - image.min()
    if mask_path.is_file():
        mask = T.LoadImage(image_only=True, ensure_channel_first=True)(str(mask_path))
        if mask.shape != image.shape or not torch.allclose(mask.affine, image.affine, atol=1e-4):
            raise ValueError(f"Mask and T1w grids differ for {path.parent.name}")
        image[mask <= 0] = 0
    if image.max() <= 0:
        raise ValueError(f"Empty scan at {path}")
    return transform(image).as_tensor().unsqueeze(0)


@torch.inference_mode()
def extract(input_dir, output_csv, weights_dir):
    paths = sorted(Path(input_dir).glob("*/normalized.nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No TurboPrep scans in {input_dir}")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = _load_encoder(weights_dir, device)
    # FastSurfer brain masks used for ANCHOR were stored in LIA order.
    transform = T.Compose([
        T.Orientation(axcodes="LIA"),
        T.CropForeground(),
        T.Spacing(pixdim=(1.25, 1.25, 1.25), mode="nearest"),
        T.SpatialPad(spatial_size=(128, 128, 128)),
        T.ScaleIntensityRangePercentiles(lower=0.05, upper=99.95, b_min=0, b_max=1),
        T.CenterSpatialCrop(roi_size=(128, 128, 128)),
    ])
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", *(f"f{i}" for i in range(768))])
        for i, path in enumerate(paths, 1):
            volume = _prepare(path, transform).to(device)
            features = torch.nn.functional.adaptive_avg_pool3d(encoder(volume)[4], 1).flatten()
            if features.numel() != 768 or not torch.isfinite(features).all():
                raise ValueError(f"Invalid embedding for {path.parent.name}")
            writer.writerow([path.parent.name, *features.tolist()])
            if i % 100 == 0 or i == len(paths):
                print(f"[ANCHOR] {i}/{len(paths)} scans", flush=True)

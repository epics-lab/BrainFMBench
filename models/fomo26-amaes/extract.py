"""FOMO26 baseline (AMAES, ResEnc UNet B pretrained on FOMO300K): frozen encoder features.

Follows the FOMO26 reference extraction (fomo26/fomo-lp, pipeline/embed_all.py), as
described by the FOMO organizers:
  - raw T1w, reoriented to RAS with nibabel.as_closest_canonical, native voxel spacing
  - volume-wise z-score including background, pad with the minimum, center crop 160^3
    (asparagus CPU_clsreg_val_test_transforms_crop)
  - resenc_unet_b_clsreg(input_channels=1, dimensions="3D", late_fusion=True)
  - deepest encoder feature map (skips[-1]), global average pooled -> 320 dims

Input is <input_dir>/<subject_id>/T1w.nii.gz (preprocessing: raw). The checkpoint is
read from weights_dir; compute nodes are offline, nothing is downloaded at runtime.
"""
import csv
import glob
import os

import nibabel as nib
import numpy as np
import torch

from asparagus.modules.networks.resenc_unet import resenc_unet_b_clsreg
from asparagus.modules.transforms.presets import CPU_clsreg_val_test_transforms_crop

CKPT = "resenc_unet_b.ckpt"
TARGET = (160, 160, 160)


def load_encoder(path, device):
    model = resenc_unet_b_clsreg(input_channels=1, output_channels=3, dimensions="3D", late_fusion=True)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    keys = set(model.state_dict())
    for prefix in ("model.", "module.", ""):
        cand = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)} if prefix else sd
        if set(cand) & keys:
            sd = cand
            break
    enc = {k for k in keys if k.startswith("encoder.")}
    missing = sorted(enc - set(sd))
    if not enc or missing:
        raise RuntimeError(f"encoder weights not fully loaded: {len(missing)} of {len(enc)} missing, e.g. {missing[:3]}")
    model.load_state_dict({k: v for k, v in sd.items() if k in keys}, strict=False)
    print(f"[fomo26-amaes] loaded all {len(enc)} encoder tensors", flush=True)
    return model.to(device).eval()


def load_ras(path):
    img = nib.as_closest_canonical(nib.load(path))
    arr = np.asarray(img.get_fdata(), dtype=np.float32)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"expected a 3D volume, got {arr.shape} from {path}")
    return torch.from_numpy(arr).unsqueeze(0)  # (1, D, H, W)


def extract(input_dir, output_csv, weights_dir):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_encoder(os.path.join(weights_dir, CKPT), device)
    for p in model.parameters():
        p.requires_grad = False
    transform = CPU_clsreg_val_test_transforms_crop(target_size=TARGET, normalize=True)

    paths = sorted(glob.glob(os.path.join(input_dir, "*", "T1w.nii.gz")))
    print(f"[fomo26-amaes] {len(paths)} scans in {input_dir}, device {device}", flush=True)
    rows = []
    with torch.no_grad():
        for i, path in enumerate(paths, 1):
            sid = os.path.basename(os.path.dirname(path))
            x = transform({"image": load_ras(path), "transforms_applied": {}})["image"]
            skips = model._encode(x.unsqueeze(0).to(device))
            deepest = skips[-1] if isinstance(skips, (list, tuple)) else skips
            vec = torch.nn.functional.adaptive_avg_pool3d(deepest, 1).flatten().float().cpu().numpy()
            rows.append((sid, vec))
            if i % 50 == 0 or i == len(paths):
                print(f"[fomo26-amaes] {i}/{len(paths)}", flush=True)
    if not rows:
        raise SystemExit(f"no T1w.nii.gz found under {input_dir}")

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject_id"] + [f"f{j}" for j in range(len(rows[0][1]))])
        for sid, vec in rows:
            w.writerow([sid] + [f"{v:.7g}" for v in vec])
    print(f"[fomo26-amaes] wrote {len(rows)} x {len(rows[0][1])} -> {output_csv}", flush=True)

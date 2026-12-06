"""Save all encoder tokens per subject for attentive probing (pilot, not part of the leaderboard).

Writes, per dataset:
  <out_dir>/<DATASET>_tokens.npy   float16 memmap of shape [n_subjects, n_tokens, dim]
  <out_dir>/<DATASET>_ids.txt      one subject_id per line, same order

Usage:
  python extract_tokens.py <model> <scans_dir> <weights_dir> <out_dir> <DATASET>

Models and what scans_dir holds:
  brain2vec         the preprocessed Brain2Vec scans (<subject_id>.nii.gz), i.e. the
                    brain2vec_aligned_scans folder produced by models/brain2vec/preprocess.py
  neurojepa-b/-l    the turboprep-affine folder (<subject_id>/normalized.nii.gz and mask.nii.gz);
                    the 576 final-layer patch tokens that models/neuro-jepa*/extract.py averages
  dinov3d           the turboprep folder (<subject_id>/normalized.nii.gz); x_norm_patchtokens,
                    where models/dinov3d-neuro/extract.py keeps the CLS token
  nnfoundation-vit  the turboprep-affine folder (<subject_id>/normalized.nii.gz and mask.nii.gz);
                    the block 30 tokens that models/nnfoundation-vit/extract.py averages over the
                    brain mask. The 24^3 grid (13,824 tokens) does not fit in memory for the probe,
                    so each 2x2x2 cell is averaged over its brain tokens only, giving 12^3 = 1,728
                    tokens; cells with no brain tokens are zero
Each model's input pipeline is imported from its folder in models/, so tokens come from exactly
the same inputs as the leaderboard features.
"""
import glob
import importlib.util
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


def _benchmark_extract(slug):
    """Import models/<slug>/extract.py, the model's own leaderboard code"""
    path = Path(__file__).resolve().parents[2] / "models" / slug / "extract.py"
    spec = importlib.util.spec_from_file_location(f"bfb_{slug.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _turboprep_scans(scans_dir):
    return sorted(glob.glob(os.path.join(scans_dir, "*", "normalized.nii.gz")))


def neurojepa_tokens(slug):
    def tokens(scans_dir, weights_dir, device):
        ex = _benchmark_extract(slug)
        torch.manual_seed(ex.SEED)
        model, trans = ex.load_model(weights_dir, device), ex._transforms()
        with torch.no_grad():
            for p in _turboprep_scans(scans_dir):
                d = trans({"image": p, "mask": os.path.join(os.path.dirname(p), "mask.nii.gz")})
                x = torch.as_tensor(d["image"]).as_subclass(torch.Tensor)[None].to(device)
                tok, _ = model(x)  # [1, 576, dim], the tokens the leaderboard feature averages
                yield os.path.basename(os.path.dirname(p)), tok[0].half().cpu().numpy()
    return tokens


def dinov3d_tokens(scans_dir, weights_dir, device):
    ex = _benchmark_extract("dinov3d-neuro")
    sys.path.insert(0, ex.DINOV3D_SRC)
    from dinov3.inference.load import load_teacher_model_for_inference
    torch.manual_seed(0)
    model, _ = load_teacher_model_for_inference(os.path.join(weights_dir, "config.yaml"),
                                                os.path.join(weights_dir, "teacher_checkpoint.pth"), device="cpu")
    model.to(device).eval()
    with torch.no_grad():
        for p in _turboprep_scans(scans_dir):
            out = model.forward_features(ex.load_volume(p).to(device))
            yield os.path.basename(os.path.dirname(p)), out["x_norm_patchtokens"][0].half().cpu().numpy()


def nnfoundation_vit_tokens(scans_dir, weights_dir, device):
    ex = _benchmark_extract("nnfoundation-vit")
    torch.manual_seed(0)
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model = ex.NNFoundationViTEncoder()
    model.load_checkpoint(os.path.join(weights_dir, "checkpoint_final.pth"))
    model.eval().to(device)
    g, d = ex.GRID[0], ex.DIM
    with torch.no_grad():
        for p in _turboprep_scans(scans_dir):
            img, mask = ex.load_subject(os.path.dirname(p))
            img, mask = img.to(device), mask.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                tok = model(img[None, None])[0].float()  # [13824, dim], same order as the mask below
            brain = (torch.nn.functional.max_pool3d(mask[None, None], ex.PATCH) > 0).float().reshape(1, 1, g, g, g)
            grid = tok.T.reshape(1, d, g, g, g) * brain
            summed = torch.nn.functional.avg_pool3d(grid, 2) * 8
            count = torch.nn.functional.avg_pool3d(brain, 2) * 8
            pooled = (summed / count.clamp_min(1)).flatten(2)[0].T  # [1728, dim], masked mean per cell
            yield os.path.basename(os.path.dirname(p)), pooled.half().cpu().numpy()


MODELS = {"brain2vec": brain2vec_tokens,
          "neurojepa-b": neurojepa_tokens("neuro-jepa"),
          "neurojepa-l": neurojepa_tokens("neuro-jepa-large"),
          "dinov3d": dinov3d_tokens,
          "nnfoundation-vit": nnfoundation_vit_tokens}


def count_scans(model, scans_dir):
    if model == "brain2vec":
        return len([f for f in os.listdir(scans_dir) if f.endswith(".nii.gz")])
    return len(_turboprep_scans(scans_dir))


def main(model, scans_dir, weights_dir, out_dir, dataset):
    device = os.environ.get("TOKENS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    n = count_scans(model, scans_dir)
    mm, ids = None, []
    for i, (sid, tok) in enumerate(MODELS[model](scans_dir, weights_dir, device)):
        if mm is None:
            mm = np.lib.format.open_memmap(os.path.join(out_dir, f"{dataset}_tokens.npy"),
                                           mode="w+", dtype=np.float16, shape=(n,) + tok.shape)
            print(f"[tokens] {model}/{dataset}: {n} subjects x {tok.shape} on {device}", flush=True)
        if tok.shape != mm.shape[1:]:  # one memmap per dataset needs the same token grid for every subject
            raise SystemExit(f"{sid}: tokens {tok.shape}, expected {mm.shape[1:]}")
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

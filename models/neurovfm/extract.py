"""BrainFMBench wrapper for the released NeuroVFM encoder."""

import csv
import math
import tempfile
from pathlib import Path


EMBEDDING_DIM = 768
CHECKPOINT_FILES = ("config.json", "pytorch_model.bin")


def _input_scans(input_dir):
    subject_dirs = sorted(
        path for path in Path(input_dir).iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not subject_dirs:
        raise ValueError(f"No subject directories found in {input_dir}")

    scans = []
    for subject_dir in subject_dirs:
        scan = subject_dir / "T1w.nii.gz"
        if not scan.is_file():
            raise FileNotFoundError(f"Missing raw T1w scan: {scan}")
        scans.append((subject_dir.name, scan))
    return scans


def _load_encoder(weights_dir):
    weights_dir = Path(weights_dir).resolve()
    missing = [name for name in CHECKPOINT_FILES if not (weights_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing NeuroVFM checkpoint files in {weights_dir}: {', '.join(missing)}. "
            "Stage them with an authorized Hugging Face account before extraction."
        )

    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("NeuroVFM extraction requires a CUDA GPU with BF16 support.")

    from neurovfm import load_encoder

    torch.manual_seed(0)
    return load_encoder(str(weights_dir), device="cuda")


def _embed_scan(encoder, preprocessor, scan):
    batch = preprocessor.load_study(scan, modality="mri")
    patch_count = batch["img"].shape[0]
    if patch_count == 0:
        raise ValueError("Native preprocessing returned no retained MRI patches")

    # The native MRI preprocessor has already removed background patches.
    tokens = encoder.embed(batch, use_amp=True)
    if tuple(tokens.shape) != (patch_count, EMBEDDING_DIM):
        raise ValueError(
            f"Expected one {EMBEDDING_DIM}-D embedding per retained patch "
            f"({patch_count} total), got {tuple(tokens.shape)}"
        )
    features = tokens.float().mean(dim=0).cpu().tolist()
    if not all(math.isfinite(value) for value in features):
        raise ValueError("Non-finite values in the pooled embedding")
    return features


def extract(input_dir, output_csv, weights_dir):
    """Write one frozen image embedding per subject from raw T1w NIfTI files."""
    scans = _input_scans(input_dir)
    encoder, preprocessor = _load_encoder(weights_dir)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        # Publish the CSV only when all subjects have succeeded.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output_csv.parent,
            prefix=f".{output_csv.name}.", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(["subject_id", *(f"f{i}" for i in range(EMBEDDING_DIM))])
            for subject_id, scan in scans:
                try:
                    features = _embed_scan(encoder, preprocessor, scan)
                except Exception as exc:
                    raise RuntimeError(
                        f"NeuroVFM extraction failed for subject {subject_id!r}: {exc}"
                    ) from exc
                writer.writerow([subject_id, *features])
        temp_path.replace(output_csv)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

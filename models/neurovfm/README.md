# NeuroVFM

This submission evaluates the [released NeuroVFM encoder](https://huggingface.co/mlinslab/neurovfm-encoder) from Kondepudi et al. ([Nature Medicine](https://doi.org/10.1038/s41591-026-04497-1)). BrainFMBench provides each original `T1w.nii.gz`. The wrapper applies NeuroVFM's native MRI preprocessing and frozen encoder, then averages the retained patch embeddings in FP32 to produce a 768-dimensional vector per subject. It does not fit a readout or use any NeuroVFM diagnostic head.

## Stage the gated checkpoint

The checkpoint is gated under CC BY-NC-SA 4.0. Once your Hugging Face account has access, set `NEUROVFM_REVISION` to the encoder repository's commit SHA for this run. Download both files to the model's staging directory from a machine with internet access. [Hugging Face CLI guide](https://huggingface.co/docs/huggingface_hub/en/guides/cli#download-to-a-local-folder)

```bash
hf auth login
hf download mlinslab/neurovfm-encoder config.json pytorch_model.bin \
  --revision "$NEUROVFM_REVISION" \
  --local-dir /path/to/neurovfm/weights
```

If you download elsewhere, copy the two files into the cluster's `neurovfm/weights/` staging directory. BrainFMBench passes that directory as `weights_dir`. The extractor loads both files locally and does not need a network connection or Hugging Face credentials on the compute node. Record the revision for reproducibility and keep credentials and checkpoint files out of Git.

## GPU runtime

Build the model's prestaged `venv/` from the [pinned NeuroVFM source](https://github.com/MLNeurosurg/neurovfm/tree/9240021d4ef5c262b21cee5d219c2adf65f4d42f). The reference environment uses Python 3.10.14 and PyTorch 2.5.0. It needs a BF16-capable CUDA GPU and compatible FlashAttention fused ops and Triton kernels, even when the attention call uses the standard PyTorch path. The shared BrainFMBench environment is not assumed to include this stack.

`cluster_only` skips the hosted CPU smoke test. Before merging, verify the prestaged environment and gated files by running the adapter on a representative T1w scan on the cluster. The requested walltime is an initial allocation, not a measured runtime.

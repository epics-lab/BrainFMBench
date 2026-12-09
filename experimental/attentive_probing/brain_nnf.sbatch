#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=1:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-1
#SBATCH --output=logs/brain_nnf_%a.out
# nnFoundationViT: keep brain cells only, check the mean with the linear probe, then the attentive probe.
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/brain_nnf.sbatch
DS=(HBN NKI); D=${DS[$SLURM_ARRAY_TASK_ID]}
SCRATCH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench; T=$SCRATCH/attentive_tokens
source $SCRATCH/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=$SCRATCH/brain2vec_ap
python -u experimental/attentive_probing/brain_tokens.py $T/nnfoundation-vit $T/nnfoundation-vit-brain $D
python -u - "$T/nnfoundation-vit-brain/${D}_mean.csv" "$D" <<'PY'
import sys
import numpy as np
sys.path.insert(0, "eval")
from scorer import score
f, d = sys.argv[1:3]
r = score(f, f"labels/{d}.csv", d, "sex", "nnf_token_mean", "linear")
print(f"[linear check] {d}/sex:", {k: round(float(np.mean(v)), 3) for k, v in r.items()
      if k.startswith("test_") and isinstance(v, (list, tuple)) and v})
PY
python -u experimental/attentive_probing/attentive_probe.py $T/nnfoundation-vit-brain $D sex \
  experimental/attentive_probing/results/nnfoundation-vit_${D}_sex_bfb.json

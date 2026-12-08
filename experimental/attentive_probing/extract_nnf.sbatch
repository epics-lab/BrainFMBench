#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=3:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-1
#SBATCH --output=logs/tokens_nnf_%a.out
# Save nnFoundationViT block 30 tokens on HBN and NKI, in its benchmark venv, on its leaderboard inputs.
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/extract_nnf.sbatch
# 0 HBN, 1 NKI
DS=(HBN NKI); D=${DS[$SLURM_ARRAY_TASK_ID]}
SCRATCH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench; RUNS=$SCRATCH/openmribench_ci_runs
source $RUNS/nnfoundation-vit/venv/bin/activate
python -u experimental/attentive_probing/extract_tokens.py nnfoundation-vit $SCRATCH/OpenMRIdatasets/$D/turboprep-affine \
  $RUNS/nnfoundation-vit/weights $SCRATCH/attentive_tokens/nnfoundation-vit $D

#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=1:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-1
#SBATCH --output=logs/probe_nnf_%a.out
# Attentive probe, default setup, sex, for nnFoundationViT on HBN and NKI, after extract_nnf.sbatch.
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/probe_nnf.sbatch
DS=(HBN NKI); D=${DS[$SLURM_ARRAY_TASK_ID]}
SCRATCH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench
source $SCRATCH/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=$SCRATCH/brain2vec_ap
python -u experimental/attentive_probing/attentive_probe.py $SCRATCH/attentive_tokens/nnfoundation-vit $D sex \
  experimental/attentive_probing/results/nnfoundation-vit_${D}_sex_bfb.json

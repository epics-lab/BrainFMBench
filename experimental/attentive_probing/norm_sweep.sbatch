#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=1:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-5
#SBATCH --output=logs/norm_%a.out
# Token standardization and class-balanced loss, lr 1e-4 (brain2vec preset), HBN and NKI sex.
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/norm_sweep.sbatch
DS=(HBN HBN HBN NKI NKI NKI)
NAME=(norm bal norm_bal norm bal norm_bal)
OPTS=("--normalize" "--balanced" "--normalize --balanced" "--normalize" "--balanced" "--normalize --balanced")
i=$SLURM_ARRAY_TASK_ID
source /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap
python -u experimental/attentive_probing/attentive_probe.py /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/attentive_tokens/brain2vec ${DS[$i]} sex \
    experimental/attentive_probing/results/brain2vec_${DS[$i]}_sex_lr1e-4_${NAME[$i]}.json --preset brain2vec --lr 1e-4 ${OPTS[$i]}

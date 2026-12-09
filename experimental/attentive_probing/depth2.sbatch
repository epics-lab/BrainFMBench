#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=2:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-3
#SBATCH --output=logs/depth2_%a.out
# depth 2 attentive probe, Brain2Vec sex: 0 HBN raw, 1 HBN norm, 2 NKI raw, 3 NKI norm
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/depth2.sbatch
i=$SLURM_ARRAY_TASK_ID
DS=(HBN NKI); D=${DS[$((i / 2))]}
OPT=("--balanced" "--normalize --balanced"); ONAME=(bal norm_bal)
o=$(( i % 2 ))
source /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap
python -u experimental/attentive_probing/attentive_probe.py /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/attentive_tokens/brain2vec $D sex \
  experimental/attentive_probing/results/brain2vec_${D}_sex_simple_depth2_${ONAME[$o]}.json --preset brain2vec --lr 1e-4 --depth 2 ${OPT[$o]}

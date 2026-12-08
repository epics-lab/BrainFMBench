#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=1:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-11
#SBATCH --output=logs/both_%a.out
# 2 setups x 3 options x 2 datasets, Brain2Vec sex
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/both_sweep.sbatch
i=$SLURM_ARRAY_TASK_ID
DS=(HBN NKI); D=${DS[$((i / 6))]}
SETUP=("--preset brain2vec --lr 1e-4" "--preset neurojepa"); SNAME=(simple vjepa2)
OPT=("--normalize" "--balanced" "--normalize --balanced"); ONAME=(norm bal norm_bal)
s=$(( (i % 6) / 3 )); o=$(( i % 3 ))
source /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap
python -u experimental/attentive_probing/attentive_probe.py /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/attentive_tokens/brain2vec $D sex \
  experimental/attentive_probing/results/brain2vec_${D}_sex_${SNAME[$s]}_${ONAME[$o]}.json ${SETUP[$s]} ${OPT[$o]}

#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=2:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-3
#SBATCH --output=logs/sweep_%a.out
# Brain2Vec HBN sex: Neuro-JEPA preset, and weight decay (L2) at lr 1e-4 with the brain2vec preset.
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/sweep.sbatch
NAME=(neurojepa wd1e-5 wd0.3 wd1.0)
OPTS=("--preset neurojepa" "--lr 1e-4 --wd 1e-5" "--lr 1e-4 --wd 0.3" "--lr 1e-4 --wd 1.0")
i=$SLURM_ARRAY_TASK_ID
source /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap
python experimental/attentive_probing/attentive_probe.py /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/attentive_tokens/brain2vec HBN sex \
    experimental/attentive_probing/results/brain2vec_HBN_sex_${NAME[$i]}.json --preset brain2vec ${OPTS[$i]}

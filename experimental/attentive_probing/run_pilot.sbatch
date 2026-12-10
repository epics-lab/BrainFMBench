#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=3:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-1
#SBATCH --output=logs/pilot_%a.out
# Attentive probing pilot: Brain2Vec tokens, sex, NKI and HBN.
# Before submitting, on a login node (compute nodes are offline); pinned to the reviewed commit:
#   git clone -b attentive_probing https://github.com/CBICA/Brain2Vec /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap && git -C /home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap checkout 8202bda
# Submit from the BrainFMBench repo root on Rorqual:
#   mkdir -p logs && sbatch experimental/attentive_probing/run_pilot.sbatch
set -euo pipefail
DS=(NKI HBN); D=${DS[$SLURM_ARRAY_TASK_ID]}
RUN=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/openmribench_ci_runs/brain2vec
TOK=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/attentive_tokens/brain2vec
source $RUN/venv/bin/activate
export PYTHONPATH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/brain2vec_ap   # AttentiveClassifier lives on this branch
if [ ! -f $TOK/${D}_ids.txt ]; then
    python experimental/attentive_probing/extract_tokens.py brain2vec \
        $RUN/$D/preprocessed/brain2vec_aligned_scans $RUN/weights $TOK $D
fi
python experimental/attentive_probing/attentive_probe.py $TOK $D sex \
    experimental/attentive_probing/results/brain2vec_${D}_sex.json --preset brain2vec --epochs 30

#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=1:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-9
#SBATCH --output=logs/more_%a.out
# Attentive probe, sex, HBN and NKI, after extract_more.sbatch.
# 0-5: default setup (bfb preset) for neurojepa-b, neurojepa-l, dinov3d, each on HBN then NKI
# 6-9: Neuro-JEPA's own fine-tuning preset, with standardized tokens and balanced loss, for neurojepa-b and -l
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/probe_more.sbatch
i=$SLURM_ARRAY_TASK_ID
DS=(HBN NKI); D=${DS[$(( i % 2 ))]}
if [ $i -lt 6 ]; then
  MODEL=(neurojepa-b neurojepa-l dinov3d); M=${MODEL[$(( i / 2 ))]}; SETUP=""; NAME=bfb
else
  MODEL=(neurojepa-b neurojepa-l); M=${MODEL[$(( (i - 6) / 2 ))]}; SETUP="--preset neurojepa --normalize --balanced"; NAME=neurojepa_norm_bal
fi
SCRATCH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench
source $SCRATCH/openmribench_ci_runs/brain2vec/venv/bin/activate
export PYTHONPATH=$SCRATCH/brain2vec_ap
python -u experimental/attentive_probing/attentive_probe.py $SCRATCH/attentive_tokens/$M $D sex \
  experimental/attentive_probing/results/${M}_${D}_sex_${NAME}.json $SETUP

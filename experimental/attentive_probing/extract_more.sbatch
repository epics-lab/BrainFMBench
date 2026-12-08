#!/bin/bash
#SBATCH --account=def-glatard
#SBATCH --time=3:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-5
#SBATCH --output=logs/tokens_%a.out
# Save all encoder tokens for Neuro-JEPA-B, Neuro-JEPA-L and Dinov3D-neuro on HBN and NKI.
# Each model runs in its benchmark environment, on the same inputs as its leaderboard features.
# Submit from the BrainFMBench repo root on Rorqual: sbatch experimental/attentive_probing/extract_more.sbatch
# 0 neurojepa-b HBN, 1 neurojepa-b NKI, 2 neurojepa-l HBN, 3 neurojepa-l NKI, 4 dinov3d HBN, 5 dinov3d NKI
i=$SLURM_ARRAY_TASK_ID
MODEL=(neurojepa-b neurojepa-l dinov3d); SLUG=(neuro-jepa neuro-jepa-large dinov3d-neuro)
PREP=(turboprep-affine turboprep-affine turboprep)
m=$(( i / 2 )); DS=(HBN NKI); D=${DS[$(( i % 2 ))]}
SCRATCH=/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench; RUNS=$SCRATCH/openmribench_ci_runs
# same environment as the benchmark runner: the shared Python module, plus the model's venv if it has one
module load StdEnv/2023 python/3.11
if [ -d $RUNS/${SLUG[$m]}/venv ]; then source $RUNS/${SLUG[$m]}/venv/bin/activate; fi
python -u experimental/attentive_probing/extract_tokens.py ${MODEL[$m]} $SCRATCH/OpenMRIdatasets/$D/${PREP[$m]} \
  $RUNS/${SLUG[$m]}/weights $SCRATCH/attentive_tokens/${MODEL[$m]} $D

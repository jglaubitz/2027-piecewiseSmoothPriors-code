#!/bin/bash
# Slurm array job: one line of a task list per array task. Submit from the root of the repository, e.g. for the 120 tasks of tasks/horst1d.txt
# (the first line of every task list is a comment, so the tasks are the lines 2, ..., 121):
#   export TASKS=tasks/horst1d.txt OUT=/path/to/scratch VENV=/path/to/venv
#   mkdir -p $OUT/chains $OUT/means $OUT/horst $OUT/ct $OUT/sens hpc/logs
#   sbatch -A <account> --export=ALL --array=2-121 hpc/array.sbatch
# Afterwards, run the summary of the stage on one core:  OUT=/path/to/scratch ./reproduce.sh horst1d-summary
#SBATCH -J pwsmooth
#SBATCH -n 1
#SBATCH -c 1
#SBATCH -t 12:00:00
#SBATCH --mem=4G
#SBATCH -o hpc/logs/%x_%A_%a.out
set -e; cd "$SLURM_SUBMIT_DIR"; source "$VENV/bin/activate"
export PY=python PYTHONPATH=code OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS"); echo "task ${SLURM_ARRAY_TASK_ID}: $LINE"; eval "$LINE"

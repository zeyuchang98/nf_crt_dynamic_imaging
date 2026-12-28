#!/bin/bash
# Aligned truth scores of a 3D dce_moby run (evaluation/moby_aligned_scores.py, METRICS.md 3.11)
# as a Slurm job array: task k of n does its share of the respiratory phases for one step on one
# node and writes OUT/partials/STEP_rank_k_of_n.npz. The aligned step reads every motion partial,
# so submit it with a dependency on the motion array. Merge afterwards (sums only, no data):
# `moby_aligned_scores merge --out OUT` may run anywhere, e.g. locally on a copy.
#
# Submit from the repository root on Vista, choosing queue, wall time and the task count n:
#   sbatch -p gh -t 01:00:00 --array=0-7 motion_static/experiments/vista/aligned_scores.sbatch \
#       motion RUN OUT --epsilon 1e-6 --device cuda
# then, with the job id ID that it prints (Vista's sbatch also prints a banner to stdout, so
# capturing --parsable output does not give the id alone):
#   sbatch -p gh -t 01:00:00 --array=0-7 --dependency=afterok:ID \
#       motion_static/experiments/vista/aligned_scores.sbatch aligned RUN OUT --epsilon 1e-6 \
#       --artery-connectivity none --device cuda
# The array must run 0..n-1 (n = SLURM_ARRAY_TASK_COUNT). Each task's log, with the code commit
# and the peak host memory, is motion_static/results/slurm-ARRAYJOB_TASK.log.
#SBATCH -J nf_aligned
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A ASC25089
#SBATCH -o motion_static/results/slurm-%A_%a.log

# The venv's python needs this module's libpython; load gcc first, in a separate call.
module load gcc/15.1.0
module load python3/3.11.8
set -eo pipefail

if [ "$SLURM_ARRAY_TASK_MIN" != 0 ] || [ "$SLURM_ARRAY_TASK_MAX" != $((SLURM_ARRAY_TASK_COUNT - 1)) ]; then
    echo "the array must be 0..n-1, got $SLURM_ARRAY_TASK_MIN..$SLURM_ARRAY_TASK_MAX of $SLURM_ARRAY_TASK_COUNT" >&2
    exit 1
fi
export OMP_NUM_THREADS=16

step=$1
run=$2
out=$3
shift 3
echo "code commit: $(git rev-parse HEAD); step $step; task $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -v "$WORK/envs/nf-crt/bin/python" -m motion_static.evaluation.moby_aligned_scores \
    "$step" --run "$run" --out "$out" --rank "$SLURM_ARRAY_TASK_ID" --world-size "$SLURM_ARRAY_TASK_COUNT" "$@"

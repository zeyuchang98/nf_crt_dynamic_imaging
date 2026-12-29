#!/bin/bash
# Per-voxel sums for the error analysis of a 3D dce_moby run (evaluation/moby_error_sums.py,
# METRICS.md 3.12) as a Slurm job array: task k of n does its share of the respiratory phases on
# one node and writes OUT/partials/sums_rank_k_of_n.npz.
#
# Submit from the repository root on Vista, choosing queue, wall time and the task count n:
#   sbatch -p gh -t 01:00:00 --array=0-7 motion_static/experiments/vista/error_sums.sbatch \
#       RUN OUT --epsilon 1e-6 --aligned RUN/aligned_scores --rank-check RUN/rank_check --device cuda
# then, with the job id ID that it prints, add the partials and sample the spatial bases:
#   sbatch -p gh -t 00:30:00 --dependency=afterok:ID motion_static/experiments/vista/evaluate.sbatch \
#       motion_static.evaluation.moby_error_sums maps --run RUN --out OUT --epsilon 1e-6 \
#       --aligned RUN/aligned_scores --rank-check RUN/rank_check --device cuda
# Copy OUT/error_sums.npz and run `moby_error_analysis --out OUT` locally.
# The array must run 0..n-1 (n = SLURM_ARRAY_TASK_COUNT). Each task's log, with the code commit
# and the peak host memory, is motion_static/results/slurm-ARRAYJOB_TASK.log.
#SBATCH -J nf_errsums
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
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_ON_NODE  # the matrix products of the sums

run=$1
out=$2
shift 2
echo "code commit: $(git rev-parse HEAD); task $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -v "$WORK/envs/nf-crt/bin/python" -m motion_static.evaluation.moby_error_sums sums \
    --run "$run" --out "$out" --rank "$SLURM_ARRAY_TASK_ID" --world-size "$SLURM_ARRAY_TASK_COUNT" "$@"

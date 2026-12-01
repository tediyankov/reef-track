#!/bin/bash
# One task = one video (line SLURM_ARRAY_TASK_ID of todo.txt). Submit from this folder:
#   sbatch --array=1-1 compress.sbatch            # the single-video timing test
#   sbatch --array=1-$(wc -l < todo.txt)%8 compress.sbatch   # the rest, at most 8 at a time
#   (more than ~10 at once makes RFS time out, and tasks on one node share its local disk)
# Logs: logs/<job>_<task>.out   Progress of the whole batch:  python3 rt_compress.py progress
#SBATCH --job-name=rt-compress
#SBATCH --clusters=arc
#SBATCH --partition=short
#SBATCH --time=02:00:00          # one video takes ~16-22 min; the slack covers RFS retries and disk waits
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --output=logs/%A_%a.out
#SBATCH --signal=B:TERM@300        # warn 5 min before the time limit, so the task can clean up
set -eo pipefail

module purge
module load FFmpeg/6.0-GCCcore-12.3.0
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores, local disk: $(df -h "${TMPDIR:-/tmp}" | tail -1)"
exec python3 -u rt_compress.py one "$SLURM_ARRAY_TASK_ID"   # exec: Python itself gets Slurm's stop signal

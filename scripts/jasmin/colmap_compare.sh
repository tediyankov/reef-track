#!/bin/bash
# Wat3R poses vs COLMAP poses, same scene: train WaterSplatting on the COLMAP-posed scene, render its
# held-out views and the fish-POV path, and dump the Gaussians of both models (for the cloud comparison).
#   bash ~/reefrender/jasmin/colmap_compare.sh valerio_GX020083_loop
# Needs ~/reefrender/scenes/<scene>_colmap (from `python -m reeftrack.render.colmap_sfm export` + rsync)
# and the already-trained Wat3R model ~/reefrender/outputs/watersplatting/<scene>.
set -eo pipefail
SCENE=${1:?usage: colmap_compare.sh <scene>}
WORK=${REEFRENDER:-$HOME/reefrender}
J=$WORK/jasmin
mkdir -p "$WORK/logs"
cd "$WORK/logs"
[ -d "$WORK/scenes/${SCENE}_colmap" ] || { echo "missing $WORK/scenes/${SCENE}_colmap"; exit 1; }
[ -d "$WORK/outputs/watersplatting/$SCENE" ] || echo "note: no trained Wat3R model $SCENE yet (train it too)"

train=$(sbatch --parsable "$J/train_watersplatting.sbatch" "${SCENE}_colmap")
pov=$(PATHNAME=fish_pov sbatch --parsable --dependency=afterok:$train "$J/render_fish_pov.sbatch" "${SCENE}_colmap")
dump=$(sbatch --parsable --dependency=afterok:$train --job-name=gdump --partition=orchid --account=orchid \
  --qos=orchid --gres=gpu:1 --cpus-per-task=2 --mem=32G --time=00:20:00 --output=%x_%j.log --wrap "
source ${REEFRENDER_CONDA:-$WORK/miniforge3}/etc/profile.d/conda.sh
conda activate ${REEFRENDER_CONDA:-$WORK/miniforge3}/envs/watersplatting
python $J/dump_gaussians.py $WORK/outputs/watersplatting/$SCENE
python $J/dump_gaussians.py $WORK/outputs/watersplatting/${SCENE}_colmap")
echo "submitted: train $train -> fish-POV render $pov, Gaussian dump $dump   (logs in $WORK/logs)"

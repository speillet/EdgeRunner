#!/bin/bash
# Why a trained run misses roads (edgerunner.diagnose) on 1 A40: mask, node or edge, on the fold 0
# patches that edgerunner.validate scored.
#   bash sbatch/submit.sh diagnose $DS/runs/<job_id>       (= just cluster diagnose ...)
# Writes $DS/runs/<job_id>/diagnose/diagnose.json, never metrics.json: the score does not change.
# The model code is this checkout's: the checkpoint must match its model.
# Env variables: see sbatch/common.sh.
#SBATCH --job-name=diagnose
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

RUN=${1:?usage: bash sbatch/submit.sh diagnose <run dir> [edgerunner.diagnose options]}
shift
RUN=${RUN%/}
[ -f "$RUN/last.ckpt" ] || { echo "no last.ckpt in $RUN" >&2; exit 1; }
OUT=$RUN/diagnose
if [ -z "${INDEX_DIR:-}" ] && [ -f "$RUN/index/tiles.parquet" ]; then INDEX_DIR=$RUN/index; fi
FOLDS=0
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
"$PY" -m edgerunner.diagnose "$RUN/last.ckpt" --out "$OUT" --data-root "$NVME" "$@"

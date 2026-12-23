#!/bin/bash
# Visual report of a trained run (edgerunner.report) on 1 A40: its predicted graph against BD TOPO,
# patch by patch, on the fold 0 patches that edgerunner.validate scored.
#   bash sbatch/submit.sh report $DS/runs/<job_id> [edgerunner.report options]
#                                                  (= just cluster report ...)
# Writes $DS/runs/<job_id>/report/: report.html, report.json, patches.csv, predictions.gpkg and
# figures/. Never metrics.json: the score of the run does not change. Reads the run's last.ckpt and
# its index/ when it has one (the index it was scored on). Copies the COGs of fold 0 only
# (FOLDS=... for other folds, with --folds). The model code is the run's own (trial/src) when it
# has edgerunner.report, else this checkout's: then the checkpoint must match its model.
# Env variables: see sbatch/common.sh.
#SBATCH --job-name=report
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

RUN=${1:?usage: bash sbatch/submit.sh report <run dir> [edgerunner.report options]}
shift
RUN=${RUN%/}
[ -f "$RUN/last.ckpt" ] || { echo "no last.ckpt in $RUN" >&2; exit 1; }
OUT=$RUN/report
if [ -z "${INDEX_DIR:-}" ] && [ -f "$RUN/index/tiles.parquet" ]; then INDEX_DIR=$RUN/index; fi
FOLDS=${FOLDS:-0}
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"

if [ -f "$RUN/trial/src/src/edgerunner/report.py" ]; then
  export PYTHONPATH=$RUN/trial/src/src  # the model code the checkpoint was trained with
  echo "code: $RUN/trial/src"
else
  echo "code: this checkout ($RUN has no trial/src with edgerunner.report)"
fi
"$PY" -m edgerunner.report "$RUN/last.ckpt" --out "$OUT" --data-root "$NVME" "$@"
echo "[$(date)] report in $OUT/report.html"

#!/bin/bash
# Evaluation report of a trained run (edgerunner.evaluate) on 1 A40, data copied to the NVMe.
#   bash sbatch/submit.sh eval $DS/runs/samroad_<job> [key=value...]   (= just cluster eval ...)
# Writes $DS/runs/samroad_<job>/eval_<folds>/report.html. Uses the index of the run when it was
# rebuilt there. Env variables: see sbatch/common.sh.
#SBATCH --job-name=samroad-eval
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/stores/store-DAI/tmp/speillet/logs/%x_%j.out

RUN=${1:?usage: bash sbatch/submit.sh eval <run dir> [key=value...]}
shift
if [ -z "${INDEX_DIR:-}" ] && [ -f "$RUN/index/tiles.parquet" ]; then INDEX_DIR=$RUN/index; fi
OUT=${OUT:-$RUN} CLEARML=0
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
"$PY" -m edgerunner.evaluate "$RUN" "${ARGS[@]}" "$@"

#!/bin/bash
# One trial of the autoresearch loop: the archive of a commit and of its training config, made on
# the login node by sbatch/trial_snapshot.py, trained for its `steps` on 1 node x 3 A40 (DDP),
# then scored on fold 0 by edgerunner.validate.
#   bash sbatch/submit.sh trial <bundle>          (= just cluster trial <bundle>)
# $DS/runs/<job_id>/ gets trial/ (src/, train.yaml, manifest.json: the checked archive), then
# config.yaml, tb/, last.ckpt, train.json and metrics.json, which trial_results.py collects. The
# code under test runs from trial/src; this job and common.sh come from the copy of the reference
# checkout. Arguments after the bundle are appended to the training overrides: for checks only,
# a trial keeps its settings in its config, whose hash goes to metrics.json. --time is a guard:
# SBATCH_TIMELIMIT=HH:MM:SS at submission for a longer budget. Env variables: sbatch/common.sh.
#SBATCH --job-name=trial
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

BUNDLE=${1:?usage: bash sbatch/submit.sh trial <bundle> [key=value...]}
shift
unset OUT
RUN_NAME=  # run folder named by the job id alone: $DS/runs/<job_id>
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"

TRIAL=$OUT/trial
if [ ! -f "$TRIAL/manifest.json" ]; then  # present when Slurm requeues the job
  "$PY" sbatch/trial_snapshot.py unpack "$BUNDLE" "$TRIAL"  # checks every hash of the bundle
fi
COMMIT=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["commit"])' \
  "$TRIAL/manifest.json")
echo "trial: commit $COMMIT, config $TRIAL/train.yaml"
# ClearML task of the trial, when configured (src/edgerunner/tracking.py)
export CLEARML_PROJECT=${CLEARML_PROJECT:-road_extraction/EdgeRunner/SAMRoadPP}/trials
export CLEARML_TASK_NAME=${CLEARML_TASK_NAME:-trial_${SLURM_JOB_ID}_${COMMIT:0:7}}
export PYTHONPATH=$TRIAL/src/src  # the code under test, not the copy of the reference

run_ddp -m edgerunner.train --config "$TRIAL/train.yaml" --out "$OUT" "${ARGS[@]}" \
  "sam_ckpt=$SAM_CKPT" "trainer.devices=$SLURM_NTASKS_PER_NODE" \
  "trainer.num_nodes=$SLURM_JOB_NUM_NODES" trainer.strategy=ddp "$@"
"$PY" -m edgerunner.validate "$OUT/last.ckpt" --config "$TRIAL/train.yaml" --out "$OUT" \
  --commit "$COMMIT" --data-root "$NVME"
echo "[$(date)] scores in $OUT/metrics.json"

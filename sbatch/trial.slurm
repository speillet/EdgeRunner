#!/bin/bash
# One trial of the autoresearch loop: the archive of a commit and of its training config, made on
# the login node by sbatch/trial_snapshot.py, trained for its `steps` on 1 node x 3 A40 (DDP),
# then scored on fold 0 by edgerunner.validate.
#   bash sbatch/submit.sh trial <bundle>          (= just cluster trial <bundle>)
# $DS/runs/<job_id>/ gets trial/ (src/, train.yaml, manifest.json: the checked archive), then
# config.yaml, tb/, last.ckpt, train.json and metrics.json, which trial_results.py collects. The
# code under test runs from trial/src; this job and common.sh come from the copy of the reference
# checkout. Arguments after the bundle are appended to the training overrides, for checks only
# and never on a protocol key: a trial keeps its settings in its config, whose hash goes to
# metrics.json. --time is a guard: SBATCH_TIMELIMIT=HH:MM:SS at submission for a longer budget.
# Env variables: sbatch/common.sh.
# A run longer than --time goes on in the same job: 5 min before the limit, SIGUSR1 makes Lightning
# save hpc_ckpt_<n>.ckpt in the run folder and requeue the job (same id, at most 3 times), which
# then resumes from it (edgerunner.train --resume); ckpt/last.ckpt, every 30 min, covers a job
# killed without warning. Each restart copies the data and starts up again (17-24 min), and the
# log is appended to. The final scoring is not signalled: leave it ~15 min within the limit.
# sbatch/check_protocol.py, from this checkout too, holds a trial to the evaluation protocol: it
# refuses before training a config (or an override) that changes a protocol key, and after scoring
# a score from other patches, which it renames metrics.rejected.json. The job then fails.
# submit.sh replaces the job name by <seed>-<variant>; the log stays logs/trial_<job_id>.out.
#SBATCH --job-name=trial
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=SIGUSR1@300
#SBATCH --output=logs/trial_%j.out
#SBATCH --open-mode=append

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
overrides=("${ARGS[@]}" "sam_ckpt=$SAM_CKPT" "trainer.devices=$SLURM_NTASKS_PER_NODE"
  "trainer.num_nodes=$SLURM_JOB_NUM_NODES" trainer.strategy=ddp "$@")
# protocol keys (gsd, folds, labels, infer...) of the training below against this checkout's
"$PY" sbatch/check_protocol.py config --data "$TRIAL/src/configs/data.yaml" "$TRIAL/train.yaml" \
  "${overrides[@]}"
# ClearML task of the trial, when configured (src/edgerunner/tracking.py)
export CLEARML_PROJECT=${CLEARML_PROJECT:-road_extraction/EdgeRunner/SAMRoadPP}/trials
export CLEARML_TASK_NAME=${CLEARML_TASK_NAME:-trial_${SLURM_JOB_ID}_${COMMIT:0:7}}
export PYTHONPATH=$TRIAL/src/src  # the code under test, not the copy of the reference

resume=()  # a bundle made before --resume existed would fail on it
if grep -q -- '"--resume"' "$TRIAL/src/src/edgerunner/train.py"; then resume=(--resume); fi
run_ddp -m edgerunner.train --config "$TRIAL/train.yaml" --out "$OUT" ${resume[@]+"${resume[@]}"} \
  "${overrides[@]}"
"$PY" -m edgerunner.validate "$OUT/last.ckpt" --config "$TRIAL/train.yaml" --out "$OUT" \
  --commit "$COMMIT" --data-root "$NVME"
# the trial's validate.py chooses the patches of the score: those of configs/data.yaml only
if ! "$PY" sbatch/check_protocol.py metrics "$OUT/metrics.json"; then
  mv "$OUT/metrics.json" "$OUT/metrics.rejected.json"
  exit 1
fi
echo "[$(date)] scores in $OUT/metrics.json"

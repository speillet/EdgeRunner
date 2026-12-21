#!/bin/bash
# Pipeline check on the cluster, for debugging only: minutes instead of the hours of a trial.
# edgerunner.debug cuts configs/train.yaml of the submitted checkout (uncommitted changes included,
# no archive) to 20 steps, trains it in DDP on 1 node x 3 A40 as a trial does, scores 8 patches,
# then writes debug.json: seconds per step, the hours of a trial at that pace, peak GPU memory.
# Trains on fold 1 alone, so a node copies the COGs of folds 0 and 1 only (FOLDS=... for others).
# Run folder $DS/runs/debug_<job>: never in results.tsv, a debug score never counts.
#   bash sbatch/submit.sh debug [key=value...]       (= just cluster debug ...)
# The first copy of the COGs on a node may need longer: SBATCH_TIMELIMIT=HH:MM:SS at submission.
# Env variables: see sbatch/common.sh.
#SBATCH --job-name=debug
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

unset OUT
RUN_NAME=debug
FOLDS=${FOLDS:-0 1}
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
export CLEARML_PROJECT=${CLEARML_PROJECT:-road_extraction/EdgeRunner/SAMRoadPP}/debug

run_ddp -m edgerunner.debug --out "$OUT" "${ARGS[@]}" "sam_ckpt=$SAM_CKPT" \
  'data.train_folds=["1"]' "trainer.devices=$SLURM_NTASKS_PER_NODE" \
  "trainer.num_nodes=$SLURM_JOB_NUM_NODES" trainer.strategy=ddp "$@"

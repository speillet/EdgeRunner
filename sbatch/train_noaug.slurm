#!/bin/bash
# Ablation of the augmentations (ROADMAP CP8b): the job of train.slurm without the colour
# augmentation and the mirror, rot90 only. Same length as train.slurm, on purpose: compare the
# metrics.json of both runs.
#   bash sbatch/submit.sh train_noaug [hydra overrides...]  (= just cluster train_noaug ...)
#   resume: bash sbatch/submit.sh train_noaug ckpt_path=$DS/runs/samroad_noaug_<job>/ckpt/last.ckpt
# Outputs in $DS/runs/samroad_noaug_<job>. Env variables: see sbatch/common.sh.
#SBATCH --job-name=samroad-noaug
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --output=/mnt/stores/store-DAI/tmp/speillet/logs/%x_%j.out

RUN_NAME=${RUN_NAME:-samroad_noaug}
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
run_train trainer.max_epochs=24 augment.color=false data.flip=false "$@"

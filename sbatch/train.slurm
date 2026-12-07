#!/bin/bash
# SAM-Road training with the whole recipe (ROADMAP CP8 + CP8b) on the internal cluster: 1 node x
# 3 A40 (DDP), data copied to its NVMe. 24 epochs of 1666 steps: about a night, an estimate until
# the it/s of a first run is known (progress bar of the log); another length:
# trainer.max_epochs=N after the mode, the LR schedule follows it.
#   bash sbatch/submit.sh train [hydra overrides...]  (= just cluster train ...)
#   resume: bash sbatch/submit.sh train ckpt_path=$DS/runs/samroad_<job>/ckpt/last.ckpt
# Same job with other settings: train_noaug.slurm, train_ref.slurm. Env variables: see
# sbatch/common.sh.
#SBATCH --job-name=samroad-train
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --output=/mnt/stores/store-DAI/tmp/speillet/logs/%x_%j.out

source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
run_train trainer.max_epochs=24 "$@"

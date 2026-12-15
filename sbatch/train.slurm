#!/bin/bash
# SAM-Road training with the whole recipe (ROADMAP CP8 + CP8b) on the internal cluster: 1 node x
# 3 A40 (DDP), data copied to its NVMe. 80 epochs of 1666 steps: ~42 h at the 31 min per epoch
# of job 7109 (0.95 it/s), under the 48 h limit; stops earlier after 10 epochs without a better
# val_loss (early_stop in configs/train.yaml). Another length: trainer.max_epochs=N after the
# mode, the LR schedule follows it.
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
#SBATCH --output=logs/%x_%j.out

source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
run_train trainer.max_epochs=80 "$@"

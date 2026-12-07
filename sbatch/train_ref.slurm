#!/bin/bash
# Short reference, close to the recipe before CP8 (ROADMAP): 10 epochs, Adam (no weight decay), no
# warmup, no colour augmentation, no mirror. What train.slurm and train_noaug.slurm are compared
# with. Not the former recipe itself: the LR follows a cosine instead of one step at epoch 9.
#   bash sbatch/submit.sh train_ref [hydra overrides...]  (= just cluster train_ref ...)
# Outputs in $DS/runs/samroad_ref_<job>. Env variables: see sbatch/common.sh.
#SBATCH --job-name=samroad-ref
#SBATCH --partition=jz,jz-nvme
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/stores/store-DAI/tmp/speillet/logs/%x_%j.out

RUN_NAME=${RUN_NAME:-samroad_ref}
source "$SLURM_SUBMIT_DIR/sbatch/common.sh"
run_train trainer.max_epochs=10 optim.weight_decay=0 optim.warmup_frac=0 augment.color=false \
  data.flip=false "$@"

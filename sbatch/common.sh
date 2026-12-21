#!/bin/bash
# Sourced by the .slurm jobs: environment, index, copy of the data to each node's NVMe.
# Env: DS (store with cog/, bdtopo/, checkpoints/), CONDA_ENV (env made by sbatch/setup_env.sh),
# NVME, RUN_NAME (default samroad), OUT (default $DS/runs/<RUN_NAME>_<job>, or $DS/runs/<job> when
# RUN_NAME is set empty, as for a trial; + /fold<k> for the task k of an array),
# INDEX_DIR (default $DS/index if present, else rebuilt in $OUT/index by
# edgerunner.data.index), FOLDS (folds whose COGs are copied), BDTOPO_REGIONS (BD TOPO exports
# of $DS/bdtopo copied, default "bretagne annot_depts": see sbatch/stage_data.sh), CLEARML_*
# (keys in .env: ClearML task of each run, mirroring TensorBoard, see src/edgerunner/tracking.py;
# CLEARML=0 turns it off).
# Leaves PY (python of the conda env), ARGS (Hydra overrides of configs/data.yaml for the NVMe
# copy), SAM_CKPT (SAM ViT-B weights on the NVMe) and run_ddp.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Slurm >= 22.05: srun no longer inherits --cpus-per-task from sbatch, and each rank and its data
# workers may then share a single CPU
export SRUN_CPUS_PER_TASK=${SRUN_CPUS_PER_TASK:-${SLURM_CPUS_PER_TASK:-1}}
if [ -f .env ]; then set -a; source .env; set +a; fi
# git on the nodes reads the copy on the store for the provenance of the runs (train.provenance):
# its files belong to svc_slurm (git refuses a repository it does not own: commit "unknown") and
# CIFS shows them all as 755 (every file a mode change: commit always "-dirty"). Through the
# environment: no global config written, and only the jobs see these settings.
export GIT_CONFIG_COUNT=3 \
  GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD" \
  GIT_CONFIG_KEY_1=safe.directory GIT_CONFIG_VALUE_1="$PWD/third_party/sam_road" \
  GIT_CONFIG_KEY_2=core.fileMode GIT_CONFIG_VALUE_2=false
DS=${DS:-/mnt/stores/store-DAI/pocs/datasets/road_graph_extractor}
CONDA_ENV=${CONDA_ENV:-/mnt/stores/store-DAI/tmp/speillet/envs/edgerunner}
NVME=${NVME:-/var/nvme/$USER/edgerunner}
RUN_NAME=${RUN_NAME-samroad}  # set but empty: no prefix (sbatch/trial.slurm)
OUT=${OUT:-$DS/runs/${RUN_NAME:+${RUN_NAME}_}${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then  # cross-validation: one folder per fold
  OUT=$OUT/fold$SLURM_ARRAY_TASK_ID RUN_NAME=${RUN_NAME}_fold$SLURM_ARRAY_TASK_ID
fi
FOLDS=${FOLDS:-0 1 2 3 4}
CKPT=sam_vit_b_01ec64.pth
echo "[$(date)] $SLURM_JOB_NAME nodes=$SLURM_JOB_NODELIST NVME=$NVME OUT=$OUT"
if [ "${CLEARML:-}" != 0 ] && [ -n "${CLEARML_API_HOST:-}" ]; then
  # the cluster's HTTP proxy rejects ClearML calls: reach its hosts directly
  hosts=$(for v in "$CLEARML_API_HOST" "${CLEARML_WEB_HOST:-}" "${CLEARML_FILES_HOST:-}"; do
            if [ -n "$v" ]; then echo "$v" | sed -E 's#^[a-z]+://([^:/]+).*#\1#'; fi
          done | sort -u | paste -sd,)  # an empty host must not fail the loop under set -e
  export no_proxy="$hosts${no_proxy:+,$no_proxy}" NO_PROXY="$hosts${NO_PROXY:+,$NO_PROXY}"
  echo "ClearML: $CLEARML_API_HOST (no_proxy: $hosts)"
fi

PY=$CONDA_ENV/bin/python  # ranks call the env directly: no activation
# same versions on every node: the env must come from this checkout's sbatch/requirements.txt
cmp -s sbatch/requirements.txt "$CONDA_ENV/edgerunner-requirements.txt" || {
  echo "conda env $CONDA_ENV missing or stale: bash sbatch/setup_env.sh"; exit 1; }
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}  # code of the submitted checkout
# rasterio / pyproj wheels ship their own GDAL and PROJ: data paths inherited from another conda
# env active at submission (sbatch exports it) break them
unset PROJ_DATA PROJ_LIB GDAL_DATA GDAL_DRIVER_PATH
[ -f "$DS/checkpoints/$CKPT" ] || {
  echo "missing $DS/checkpoints/$CKPT: https://dl.fbaipublicfiles.com/segment_anything/$CKPT"
  exit 1; }
mkdir -p logs "$OUT"

# --- index: the official one once copied to $DS/index, else rebuilt (same folds) in the run ---
if [ -z "${INDEX_DIR:-}" ]; then
  INDEX_DIR=$DS/index
  if [ ! -f "$INDEX_DIR/tiles.parquet" ]; then
    INDEX_DIR=$OUT/index
    "$PY" -m edgerunner.data.index "$DS/cog" "$INDEX_DIR"
  fi
fi
[ -f "$INDEX_DIR/tiles.parquet" ] || { echo "missing $INDEX_DIR/tiles.parquet"; exit 1; }
echo "index: $INDEX_DIR"

# --- copy to every node, data_root layout: index/ cog/ bdtopo/troncon/ (incremental) ---
TILES=$PWD/logs/samroad_tiles_$SLURM_JOB_ID.txt
$PY -c 'import sys, pandas as pd
t = pd.read_parquet(sys.argv[1] + "/tiles.parquet", columns=["uri", "fold"])
print("\n".join(t[t["fold"].astype(str).isin(sys.argv[2].split())]["uri"]))' \
  "$INDEX_DIR" "$FOLDS" > "$TILES"
echo "copying $(wc -l < "$TILES") COGs per node"
export DS NVME TILES INDEX_DIR CKPT
srun --ntasks-per-node=1 --ntasks="$SLURM_JOB_NUM_NODES" bash "$PWD/sbatch/stage_data.sh"

ARGS=("data_root=$NVME" data.num_workers=10)
SAM_CKPT=$NVME/$CKPT
export PYTHONUNBUFFERED=1

# DDP on every GPU of the job: one task per GPU (--ntasks-per-node = --gres=gpu), the trainer reads
# the ranks from SLURM. Arguments: the python command, e.g. run_ddp -m <module> <args...>
run_ddp() {
  export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
  # some nodes expose a soft-iWARP device that NCCL mistakes for InfiniBand: plain TCP on bond0
  export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-bond0}
  srun "$PY" "$@"
  echo "[$(date)] done, outputs in $OUT"
}

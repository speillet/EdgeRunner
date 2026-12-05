#!/bin/bash
# Conda env of the cluster jobs, on the store so that the compute nodes see it. Run once, and again
# after a uv.lock change (common.sh refuses an env built from another sbatch/requirements.txt):
#   bash sbatch/setup_env.sh                 (CONDA_ENV=<prefix> for another path)
# Python 3.12 (conda-forge), the uv.lock versions and hashes (sbatch/requirements.txt, regenerated
# by pre-commit), edgerunner in editable mode; also the sam_road submodules and the SLURM log dir.
set -euo pipefail
cd "$(dirname "$0")/.."
CONDA_ENV=${CONDA_ENV:-/mnt/stores/store-DAI/tmp/speillet/envs/edgerunner}
LOGS=/mnt/stores/store-DAI/tmp/speillet/logs  # #SBATCH --output of sbatch/*.slurm
CONDA=${CONDA_EXE:-$(command -v conda || true)}
[ -n "$CONDA" ] || { echo "conda not found: load it or install Miniforge" >&2; exit 1; }
case $PWD in
  /home/*) echo "warning: SLURM jobs cannot read $PWD, clone the repo under /mnt/stores" >&2 ;;
esac

git submodule update --init third_party/sam_road
git -C third_party/sam_road config submodule.sam.url https://github.com/htcr/segment-anything-road.git
git -C third_party/sam_road submodule update --init sam

parent=$(dirname "$CONDA_ENV")
mkdir -p "$LOGS" "$parent"
# conda envs contain symlinks: a CIFS mount without mfsymlinks would fail midway
ln -s . "$parent/.symlink_probe_$$" 2>/dev/null || {
  echo "no symlinks in $parent: choose another CONDA_ENV" >&2; exit 1; }
rm -f "$parent/.symlink_probe_$$"
[ -x "$CONDA_ENV/bin/python" ] ||
  "$CONDA" create -y -p "$CONDA_ENV" --override-channels -c conda-forge python=3.12 pip
PY=$CONDA_ENV/bin/python
"$PY" -m pip install --no-cache-dir -r sbatch/requirements.txt
"$PY" -m pip install --no-cache-dir --no-deps -e .
"$PY" -c 'import edgerunner, torch; print("torch", torch.__version__, "CUDA", torch.version.cuda)'
cp sbatch/requirements.txt "$CONDA_ENV/edgerunner-requirements.txt"  # checked by common.sh
echo "ready: conda activate $CONDA_ENV"

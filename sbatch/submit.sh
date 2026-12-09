#!/bin/bash
# Submits sbatch/<mode>.slurm from a copy of this clone on the store: jobs cannot read /home, and
# git cannot write on the CIFS store (chmod refused), so the clone itself stays in /home.
#   bash sbatch/submit.sh <mode> [key=value...]     (= just cluster <mode> ...)
# Modes: smoke, dev, train, train_noaug, train_ref, cv, eval.
# The copy (CODE) keeps .git for the provenance of the runs but not the ignored files (.env, .venv,
# data...): the variables of .env reach the job through its environment. A job reads the copy when
# it starts: submitting other code also changes the jobs still pending.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
[ -n "$mode" ] && [ -f "sbatch/$mode.slurm" ] || {
  echo "usage: bash sbatch/submit.sh <mode> [key=value...], modes:" \
    "$(ls sbatch/*.slurm | sed 's|.*/||; s|\.slurm$||' | paste -sd' ')" >&2; exit 1; }
shift
# the copy's sam_road comes from here: from an empty submodule, rsync --delete would empty it too
for f in third_party/sam_road/graph_utils.py third_party/sam_road/sam/segment_anything/__init__.py; do
  [ -f "$f" ] || { echo "missing $f: just submodules (or bash sbatch/setup_env.sh)" >&2; exit 1; }
done
CODE=${CODE:-/mnt/stores/store-DAI/tmp/speillet/EdgeRunner}
# rsync --delete removes everything else: only into a previous copy or an empty directory
if [ -n "$(ls -A "$CODE" 2>/dev/null)" ] && [ ! -d "$CODE/.git" ]; then
  echo "$CODE is not a copy of EdgeRunner: choose another CODE" >&2; exit 1
fi
mkdir -p "$CODE"
# no perms or times: the store refuses chmod and utime (its files belong to the mount's account)
rsync -rl --delete --no-perms --no-times --exclude-from=.gitignore ./ "$CODE/"
if [ -f .env ]; then set -a; source .env; set +a; fi
# Slurm logs (#SBATCH --output=logs/...) go to the copy's logs/: jobs cannot write in /home. The
# clone's logs/ becomes a link to it; /logs in .gitignore keeps rsync and git off both.
mkdir -p "$CODE/logs"  # before sbatch, which does not create it
if [ -L logs ] || rmdir logs 2>/dev/null || [ ! -e logs ]; then
  ln -sfn "$CODE/logs" logs
else
  echo "logs/ is not empty: Slurm logs in $CODE/logs" >&2
fi
cd "$CODE"
sbatch "sbatch/$mode.slurm" "$@"

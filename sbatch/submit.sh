#!/bin/bash
# Submits sbatch/<mode>.slurm from a copy of this clone on the store: jobs cannot read /home, and
# git cannot write on the CIFS store (chmod refused), so the clone itself stays in /home.
#   bash sbatch/submit.sh <mode> [key=value...]     (= just cluster <mode> ...)
# Modes: the sbatch/*.slurm files (smoke, debug, trial, report).
# The copy (CODE) keeps .git for the provenance of the runs but not the ignored files (.env, .venv,
# data...): the variables of .env reach the job through its environment. A job reads the copy when
# it starts: submitting other code also changes the jobs still pending.
# A trial's job is named <seed>-<variant>, with the parameters it changes as its Slurm comment
# (sbatch/describe_trial.py); `just jobs` lists both.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}
[ -n "$mode" ] && [ -f "sbatch/$mode.slurm" ] || {
  echo "usage: bash sbatch/submit.sh <mode> [key=value...], modes:" \
    "$(ls sbatch/*.slurm | sed 's|.*/||; s|\.slurm$||' | paste -sd' ')" >&2; exit 1; }
shift
# the copy's sam_road comes from here: from an empty submodule, rsync --delete would empty it too
for f in third_party/sam_road/graph_utils.py third_party/sam_road/dataset.py; do
  [ -f "$f" ] || { echo "missing $f: just submodules (or bash sbatch/setup_env.sh)" >&2; exit 1; }
done
CODE=${CODE:-/mnt/stores/store-DAI/tmp/speillet/EdgeRunner}
# rsync --delete removes everything else: only into a previous copy or an empty directory
if [ -n "$(ls -A "$CODE" 2>/dev/null)" ] && [ ! -d "$CODE/.git" ]; then
  echo "$CODE is not a copy of EdgeRunner: choose another CODE" >&2; exit 1
fi
mkdir -p "$CODE"
# no perms or times: the store refuses chmod and utime (its files belong to the mount's account).
# rsync still sets the permissions of the files and directories it creates (new commit, branch):
# their content is copied, but it ends with code 23. Only these attribute errors are tolerated.
log=$(mktemp)
trap 'rm -f "$log"' EXIT
attrs='failed to set (permissions|times) on'
rc=0
rsync -rl --delete --no-perms --no-times --exclude-from=.gitignore ./ "$CODE/" 2>"$log" || rc=$?
if [ "$rc" = 23 ] && grep -qE "$attrs" "$log" &&
  ! grep -qvE "$attrs|^rsync error: some files/attrs were not transferred" "$log"; then
  echo "rsync: attributes of $(grep -cE "$attrs" "$log") new files or directories refused by" \
    "the store, content copied" >&2
else
  cat "$log" >&2
  [ "$rc" = 0 ] || { echo "rsync to $CODE failed (code $rc): nothing submitted" >&2; exit "$rc"; }
fi
if [ -f .env ]; then set -a; source .env; set +a; fi
# Slurm logs (#SBATCH --output=logs/...) go to the copy's logs/: jobs cannot write in /home. The
# clone's logs/ becomes a link to it; /logs in .gitignore keeps rsync and git off both.
mkdir -p "$CODE/logs"  # before sbatch, which does not create it
if [ -L logs ] || rmdir logs 2>/dev/null || [ ! -e logs ]; then
  ln -sfn "$CODE/logs" logs
else
  echo "logs/ is not empty: Slurm logs in $CODE/logs" >&2
fi
options=()
if [ "$mode" = trial ] && [ -n "${1:-}" ]; then
  # PyYAML comes with the conda env (default: sbatch/common.sh). A missing name stops nothing.
  py=${CONDA_ENV:-/mnt/stores/store-DAI/tmp/speillet/envs/edgerunner}/bin/python
  [ -x "$py" ] || py=python3
  if described=$("$py" sbatch/describe_trial.py "$1"); then
    options=(--job-name="${described%%$'\n'*}" --comment="${described#*$'\n'}")
    echo "job ${described/$'\n'/ | }" >&2
  else
    echo "no description of $1: the job keeps the name trial" >&2
  fi
fi
cd "$CODE"
sbatch ${options[@]+"${options[@]}"} "sbatch/$mode.slurm" "$@"

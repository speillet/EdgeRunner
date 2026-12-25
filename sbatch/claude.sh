#!/bin/bash
# Starts Claude Code on the cluster login node, from this reference checkout, in a tmux session
# that outlives the ssh connection: interactive (skills slurm-trial, autoresearch by hand) or the
# night loop (sbatch/autoresearch_loop.sh).
#   bash sbatch/claude.sh [claude arguments...]     interactive, tmux session edgerunner
#   bash sbatch/claude.sh loop                      night loop, tmux session edgerunner-loop
#   AUTORESEARCH_UNTIL=07:00 bash sbatch/claude.sh loop
# Run it again to reattach to a session (detach: Ctrl-b d). It first checks what the skills use:
# claude in PATH (installed by hand), the conda env of sbatch/setup_env.sh built from this
# checkout's requirements.txt, the sam_road submodules, Slurm and the store; for the loop in
# dontAsk mode, that the allow rules cover the commands of the skills (sbatch/check_rules.py).
# The env then goes first in PATH, as `conda activate` would: `python` is its Python 3.12, the
# one the allow rules of .claude/settings.json name. First run: interactive, to log in and to
# accept the trust dialog of this folder, without which claude -p (the loop) ignores the
# project's allow rules.
# Env (or .env): DS and CONDA_ENV as in sbatch/common.sh, WAIT_WAVE_TIMEOUT_SECONDS (540), the
# AUTORESEARCH_* settings of the loop and the proxy variables, all passed into the tmux session.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; source .env; set +a; fi
DS=${DS:-/mnt/stores/store-DAI/pocs/datasets/road_graph_extractor}
CONDA_ENV=${CONDA_ENV:-/mnt/stores/store-DAI/tmp/speillet/envs/edgerunner}
export WAIT_WAVE_TIMEOUT_SECONDS=${WAIT_WAVE_TIMEOUT_SECONDS:-540}  # under a command's 10 min

die() { echo "claude.sh: $*" >&2; exit 1; }
warn() { echo "claude.sh: warning: $*" >&2; }

mode=interactive session=edgerunner
if [ "${1:-}" = loop ]; then
  mode=loop session=edgerunner-loop
  shift
  (( $# == 0 )) || die "loop takes no arguments: set AUTORESEARCH_* instead"
fi

# --- what the skills and the jobs need, checked before tmux so that errors stay on screen ---
command -v claude >/dev/null ||
  die "claude not found in PATH: install Claude Code (https://code.claude.com/docs/en/setup)"
[ -x "$CONDA_ENV/bin/python" ] ||
  die "no conda env in $CONDA_ENV: bash sbatch/setup_env.sh (CONDA_ENV=... for another path)"
cmp -s sbatch/requirements.txt "$CONDA_ENV/edgerunner-requirements.txt" ||
  die "conda env $CONDA_ENV built from another sbatch/requirements.txt: bash sbatch/setup_env.sh"
[ -f third_party/sam_road/model.py ] && [ -d third_party/sam_road/sam/segment_anything ] ||
  die "sam_road submodules missing: bash sbatch/setup_env.sh"
for tool in sbatch sacct squeue scancel; do
  command -v "$tool" >/dev/null || die "$tool not found: run this on the cluster login node"
done
[ -d "$DS/cog" ] || die "no $DS/cog: set DS (environment or .env)"
if [ "$mode" = loop ] && [ ! -f program.md ]; then
  die "program.md missing: write it from .claude/skills/autoresearch/program.template.md"
fi
if [ "$mode" = loop ] && [ "${AUTORESEARCH_PERMISSION_MODE:-dontAsk}" = dontAsk ]; then
  "$CONDA_ENV/bin/python" sbatch/check_rules.py >/dev/null ||
    die "missing allow rules, listed above: dontAsk would deny these commands of the skills"
fi

if [ -z "${TMUX:-}" ]; then  # warnings once, outside the session
  if git rev-parse --git-dir >/dev/null 2>&1; then
    echo "checkout: $(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD)"
    [ -z "$(git status --porcelain --untracked-files=no)" ] ||
      warn "uncommitted changes: submit.sh copies this tree as the jobs' infrastructure"
  fi
  if command -v curl >/dev/null &&
    ! curl -s -o /dev/null --max-time 5 https://api.anthropic.com; then
    warn "api.anthropic.com unreachable: set HTTPS_PROXY, or ask the admins (ROADMAP, phase 0)"
  fi
fi

if [ -z "${TMUX:-}" ] && command -v tmux >/dev/null; then
  # A running tmux server starts the session with its own environment, not this one: pass the
  # settings on the command line. The session runs this script again, which execs claude.
  args=("$@")
  [ "$mode" = interactive ] || args=(loop)
  forward=("DS=$DS" "CONDA_ENV=$CONDA_ENV" "PATH=$PATH")
  for name in WAIT_WAVE_TIMEOUT_SECONDS $(compgen -v AUTORESEARCH_) \
    HTTPS_PROXY HTTP_PROXY NO_PROXY https_proxy http_proxy no_proxy; do
    [ -z "${!name+set}" ] || forward+=("$name=${!name}")
  done
  if tmux has-session -t "=$session" 2>/dev/null; then
    echo "tmux session $session already running: attaching (its arguments are kept)"
  fi
  exec tmux new-session -A -s "$session" \
    "$(printf '%q ' env "${forward[@]}" bash "$PWD/sbatch/claude.sh" "${args[@]}")"
fi
[ -n "${TMUX:-}" ] || warn "tmux not found: this session ends with the ssh connection"

export DS CONDA_ENV CONDA_PREFIX=$CONDA_ENV PATH=$CONDA_ENV/bin:$PATH
# rasterio and pyproj wheels carry their own GDAL and PROJ (sbatch/common.sh)
unset PROJ_DATA PROJ_LIB GDAL_DATA GDAL_DRIVER_PATH
if [ "$mode" = interactive ]; then
  exec claude "$@"
fi
status=0
bash sbatch/autoresearch_loop.sh || status=$?
echo "autoresearch_loop.sh ended (exit $status), log in logs/. Enter closes this window."
read -r _ || true
exit "$status"

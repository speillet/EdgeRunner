#!/bin/bash
# Chains autoresearch waves with no one at the keyboard: relaunches Claude Code in print mode
# (claude -p) from the reference checkout, one call at a time. A call starts a wave or resumes
# the running one (skill autoresearch, step 0): the state lives in git, results.tsv and Slurm,
# so a call may end while its jobs still run, and the next call waits for them.
# On the login node, in tmux, from the reference checkout, with the conda env active, which
# `bash sbatch/claude.sh loop` sets up after its checks:
#   bash sbatch/autoresearch_loop.sh            stop between two calls: touch logs/autoresearch.stop
# Env: AUTORESEARCH_UNTIL (time for `date -d`, e.g. 07:00) or AUTORESEARCH_HOURS (e.g. 10, from
#   the start; with both, the earlier end counts): the end of the night. No wave starts that would
#   end after it, given AUTORESEARCH_WAVE_HOURS (5.5: a wave of 20 000-step trials, start-up and
#   scoring included); the loop then only collects the running wave and ends.
#   AUTORESEARCH_INTERVAL (seconds between calls, 900),
#   AUTORESEARCH_MAX_CALLS (48), AUTORESEARCH_BUDGET_USD (cap per call, 5),
#   AUTORESEARCH_PERMISSION_MODE (dontAsk: only the allow rules of .claude/settings.json run),
#   WAIT_WAVE_TIMEOUT_SECONDS (540, under the 10 min of a Claude Code command: wait_wave.sh then
#   ends with code 124 while the wave runs, and the call stops without collecting).
# Log: logs/autoresearch_<date>.log, with per call its result, cost and denied commands. In
# dontAsk mode a tool call that no allow rule covers is denied, not asked: a denied command in the
# log is a missing rule. The trials' worktrees live in .worktrees/ and the wave states in .waves/,
# so that project rules reach them. claude -p applies the project's allow rules only in a trusted
# workspace: run claude here once and accept the trust dialog. A call that reports an untrusted
# workspace stops the loop, since dontAsk would then deny every command.
# bypassPermissions is refused: it would run every command, not only those of the allow list.
# In dontAsk mode, the loop starts only if the allow rules cover every command of the skills
# (sbatch/check_rules.py): a denied command stops the wave, and the night with it.
set -euo pipefail
cd "$(dirname "$0")/.."

interval=${AUTORESEARCH_INTERVAL:-900}
max_calls=${AUTORESEARCH_MAX_CALLS:-48}
budget=${AUTORESEARCH_BUDGET_USD:-5}
mode=${AUTORESEARCH_PERMISSION_MODE:-dontAsk}
export WAIT_WAVE_TIMEOUT_SECONDS=${WAIT_WAVE_TIMEOUT_SECONDS:-540}
stop=logs/autoresearch.stop
mkdir -p logs .waves
log=logs/autoresearch_$(date +%Y%m%d_%H%M).log
result=$(mktemp) err=$(mktemp)
trap 'rm -f "$result" "$err"' EXIT

die() { echo "autoresearch_loop: $*" >&2; exit 1; }
[ -f program.md ] || die "program.md missing: write it from .claude/skills/autoresearch/program.template.md"
command -v claude >/dev/null || die "claude not found in PATH"
python -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null ||
  die "python is not the 3.12 of the conda env: conda activate \$CONDA_ENV"
[ "$mode" != bypassPermissions ] || die "bypassPermissions runs any command, not only the allowed ones: refused"
if [ "$mode" = dontAsk ]; then
  python sbatch/check_rules.py >/dev/null || die "missing allow rules, listed above"
fi
seconds() {  # hours (decimal) -> whole seconds, or nothing when not a number
  awk -v h="$1" 'BEGIN { if (h !~ /^[0-9]+([.][0-9]+)?$/) exit 1; printf "%d", h * 3600 }'
}
wave_seconds=$(seconds "${AUTORESEARCH_WAVE_HOURS:-5.5}") ||
  die "AUTORESEARCH_WAVE_HOURS: not a number of hours"
deadline=
if [ -n "${AUTORESEARCH_UNTIL:-}" ]; then
  deadline=$(date -d "$AUTORESEARCH_UNTIL" +%s) || die "AUTORESEARCH_UNTIL: not a time"
  (( deadline > $(date +%s) )) || deadline=$((deadline + 86400))  # 07:00 at 20:00 means tomorrow
fi
if [ -n "${AUTORESEARCH_HOURS:-}" ]; then
  night=$(seconds "$AUTORESEARCH_HOURS") || die "AUTORESEARCH_HOURS: not a number of hours"
  end=$(( $(date +%s) + night ))
  if [ -z "$deadline" ] || (( end < deadline )); then deadline=$end; fi
fi
if [ -n "$deadline" ]; then
  echo "night ends $(date -d "@$deadline" '+%F %R'); last new wave at" \
    "$(date -d "@$((deadline - wave_seconds))" '+%F %R')" | tee -a "$log"
fi
rm -f "$stop"

wave="Lance ou reprends une vague autoresearch (skill autoresearch)."
resume="Reprends la vague autoresearch en cours (skill autoresearch, étape 0), sans en lancer de nouvelle."
unattended="Session sans personne au clavier : ne pose aucune question. Si sbatch/wait_wave.sh rend le code 124, la vague tourne encore : arrête-toi sans rien collecter, l'appel suivant la reprendra."

calls=0 failures=0
while true; do
  if [ -e "$stop" ]; then echo "stop file found: end" | tee -a "$log"; break; fi
  prompt=$wave
  # a new wave only if it can end before the deadline; afterwards, only the running one
  if [ -n "$deadline" ] && (( $(date +%s) + wave_seconds > deadline )); then
    pending=$(python sbatch/trial_results.py pending)  # set -e: an unreadable results.tsv stops
    if [ -z "$pending" ]; then
      echo "no time left for a wave before the deadline, no job pending: end" | tee -a "$log"
      break
    fi
    prompt=$resume
  fi
  if (( calls >= max_calls )); then
    echo "AUTORESEARCH_MAX_CALLS=$max_calls calls made: end" | tee -a "$log"; break
  fi
  calls=$((calls + 1))
  printf '\n===== call %d, %s\n%s\n' "$calls" "$(date -Is)" "$prompt" >> "$log"
  status=0
  claude -p "$prompt $unattended" --permission-mode "$mode" --max-budget-usd "$budget" \
    --output-format json > "$result" 2> "$err" || status=$?
  cat "$err" "$result" >> "$log"
  python - "$result" <<'EOF' | tee -a "$log"
import json, sys
try:
    with open(sys.argv[1]) as f:
        r = json.load(f)
except (OSError, ValueError):
    sys.exit()
denied = r.get("permission_denials") or []
print(f"result: {r.get('subtype')}, {r.get('total_cost_usd') or 0:.2f} USD, {len(denied)} denied")
for d in denied:  # a missing allow rule: the call went on without this command
    print(f"  denied {d.get('tool_name')}: {json.dumps(d.get('tool_input'), ensure_ascii=False)[:300]}")
EOF
  if grep -qi 'has not been trusted' "$err"; then
    die "untrusted workspace: claude -p ignores the allow rules of .claude/settings.json." \
      "Run claude once in $PWD and accept the trust dialog, then restart the loop"
  fi
  if (( status == 0 )); then
    failures=0
  else
    failures=$((failures + 1))
    echo "call $calls failed (exit $status)" >> "$log"
    (( failures < 3 )) || die "3 failed calls in a row, see $log"
  fi
  sleep "$interval"
done

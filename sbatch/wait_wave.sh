#!/bin/bash
# Wait for Slurm allocations and print job_id, state and exit_code as TSV.
set -euo pipefail

if (( $# == 0 )) || [[ $1 == --help ]]; then
  echo "Usage: $0 <job_id> [<job_id> ...]"
  echo "WAIT_WAVE_INTERVAL_SECONDS (default 30), WAIT_WAVE_TIMEOUT_SECONDS (default 0, no limit)"
  (( $# > 0 )) && exit 0
  exit 2
fi

poll_seconds=${WAIT_WAVE_INTERVAL_SECONDS:-30}
max_wait_seconds=${WAIT_WAVE_TIMEOUT_SECONDS:-0}
if ! [[ "$poll_seconds" =~ ^[1-9][0-9]*$ && "$max_wait_seconds" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo "Invalid wait interval or timeout (expected seconds)" >&2
  exit 2
fi

job_ids=()
declare -A requested=() states=() exit_codes=()
for job_id in "$@"; do
  if ! [[ "$job_id" =~ ^[1-9][0-9]*(_[0-9]+)?$ ]]; then
    printf 'Invalid Slurm job ID: %s\n' "$job_id" >&2
    exit 2
  fi
  if [[ -z "${requested[$job_id]:-}" ]]; then
    job_ids+=("$job_id")
    requested[$job_id]=1
  fi
done
job_list=$(IFS=,; printf '%s' "${job_ids[*]}")
started_at=$SECONDS
accounting=(sacct --allocations --noheader --parsable2 --jobs="$job_list"
            --format=JobID%40,State%40,ExitCode)
pending=("${job_ids[@]}")

timed_out() {
  printf 'Timed out waiting for Slurm jobs: %s\n' "${pending[*]}" >&2
  exit 124
}

while true; do
  query=("${accounting[@]}")
  if (( max_wait_seconds > 0 )); then
    remaining=$((max_wait_seconds - (SECONDS - started_at)))
    (( remaining > 0 )) || timed_out
    query=(timeout "$remaining" "${accounting[@]}")
  fi
  query_exit=0
  rows=$("${query[@]}") || query_exit=$?
  if (( max_wait_seconds > 0 && query_exit == 124 )); then
    timed_out
  elif (( query_exit != 0 )); then
    printf 'Unable to query Slurm accounting for jobs %s\n' "$job_list" >&2
    exit 2
  fi
  states=()
  exit_codes=()
  while IFS='|' read -r job_id state job_exit; do
    [[ -n "$job_id" && -n "${requested[$job_id]:-}" ]] || continue
    state=${state%% *}  # CANCELLED may include the cancelling user's ID.
    state=${state%+}
    [[ "$state" != RESIZING ]] || continue  # sacct can also list older resize records.
    states[$job_id]=$state
    exit_codes[$job_id]=$job_exit
  done <<< "$rows"

  pending=()
  for job_id in "${job_ids[@]}"; do
    state=${states[$job_id]:-MISSING}
    case "$state" in
      BOOT_FAIL|CANCELLED|COMPLETED|DEADLINE|FAILED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|REVOKED|TIMEOUT)
        ;;
      *) pending+=("$job_id=$state") ;;
    esac
  done
  if (( ${#pending[@]} == 0 )); then
    printf 'job_id\tstate\texit_code\n'
    for job_id in "${job_ids[@]}"; do
      printf '%s\t%s\t%s\n' "$job_id" "${states[$job_id]}" "${exit_codes[$job_id]}"
    done
    exit 0
  fi

  delay=$poll_seconds
  if (( max_wait_seconds > 0 )); then
    remaining=$((max_wait_seconds - (SECONDS - started_at)))
    (( remaining > 0 )) || timed_out
    if (( remaining < delay )); then delay=$remaining; fi
  fi
  sleep "$delay"
done

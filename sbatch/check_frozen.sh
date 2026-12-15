#!/bin/bash
# Lancer depuis le checkout de référence. Passer la base pour un essai à plusieurs commits.
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
  echo "Usage: $0 <essai> [<base>]" >&2
  exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"
candidate=$(git rev-parse --verify --end-of-options "$1^{commit}")
base=$(git rev-parse --verify --end-of-options "${2:-$candidate^}^{commit}")

if git cat-file -e "$base:frozen.txt" 2>/dev/null; then
  frozen=$(git show "$base:frozen.txt")
else
  frozen=$(cat frozen.txt)
fi
paths=()
while IFS= read -r path; do
  [[ -z "$path" || "$path" == \#* ]] && continue
  paths+=(":(top,literal)$path")
done <<< "$frozen"
if (( ${#paths[@]} == 0 )); then
  echo "frozen.txt est vide" >&2
  exit 2
fi

changed=$(git diff --name-only --no-renames "$base" "$candidate" -- "${paths[@]}")
if [[ -n "$changed" ]]; then
  printf 'Fichiers figés modifiés dans %s :\n%s\n' "$candidate" "$changed" >&2
  exit 1
fi

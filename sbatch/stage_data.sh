#!/bin/bash
# Copie des données sur un nœud ; variables DS, NVME, TILES, INDEX_DIR, CKPT et SLURM_JOB_ID.
set -euo pipefail
t0=$(date +%s)
mkdir -p "$NVME/index" "$NVME/cog" "$NVME/bdtopo/troncon"
rsync -a "$INDEX_DIR/" "$NVME/index/"
# every region side by side in troncon/ (dept=XX partitions): bretagne, annot_depts (ext_test)...
# read_roads reads all of troncon/: a parquet file left by an older export would add its roads.
# --delete goes partition by partition, since one on troncon/ would drop the other regions.
shopt -s nullglob
parts=("$DS"/bdtopo/*/troncon/dept=*/)
[ "${#parts[@]}" -gt 0 ] || { echo "no BD TOPO partition in $DS/bdtopo/*/troncon" >&2; exit 1; }
parts=("${parts[@]%/}")
declare -A region_of=()
for part in "${parts[@]}"; do
  dept=${part##*/}
  region=${part%/troncon/*}
  region=${region##*/}
  if [ -n "${region_of[$dept]:-}" ]; then
    echo "$dept in two BD TOPO regions: ${region_of[$dept]} and $region" >&2
    exit 1
  fi
  region_of[$dept]=$region
done
for part in "${parts[@]}"; do
  rsync -a --delete "$part" "$NVME/bdtopo/troncon/"
done
for part in "$NVME"/bdtopo/troncon/dept=*/; do
  part=${part%/}
  if [ -z "${region_of[${part##*/}]:-}" ]; then
    echo "$(hostname): ${part##*/} no longer on the store, removed from the NVMe"
    rm -rf "$part"
  fi
done
shopt -u nullglob
rsync -a "$DS/checkpoints/$CKPT" "$NVME/"
split -n l/8 "$TILES" "/tmp/samroad_${SLURM_JOB_ID}_"  # 8 parallel copies from CIFS
pids=()
for f in /tmp/samroad_${SLURM_JOB_ID}_*; do
  rsync -a --files-from="$f" "$DS/cog/" "$NVME/cog/" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
rm -f /tmp/samroad_${SLURM_JOB_ID}_*
if [ "$failed" != 0 ]; then
  echo "COG staging failed on $(hostname)" >&2
  exit 1
fi
echo "$(hostname): $(du -sh "$NVME/cog" | cut -f1) of COGs in $(( $(date +%s) - t0 )) s"

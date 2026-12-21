#!/bin/bash
# Copie des données sur un nœud ; variables DS, NVME, TILES, INDEX_DIR, CKPT et SLURM_JOB_ID.
set -euo pipefail
t0=$(date +%s)
mkdir -p "$NVME/index" "$NVME/cog" "$NVME/bdtopo/regions"
rsync -a "$INDEX_DIR/" "$NVME/index/"
# BD TOPO: only the regions of the protocol, bretagne (folds 0-4, test) and annot_depts (ext_test).
# Other exports on the store (france_annot, pseudo_m75...) are left out: read_roads reads all of
# troncon/, so a stray region would add or replace roads. Two regions may share a partition
# (dept=00: roads outside any department), so each region is mirrored in regions/<region>/ and
# troncon/ is rebuilt with hard links named <region>__<file>: no file of one hides the other's.
BDTOPO_REGIONS=${BDTOPO_REGIONS:-bretagne annot_depts}
shopt -s nullglob
for region in $BDTOPO_REGIONS; do
  src=$DS/bdtopo/$region/troncon
  parts=("$src"/dept=*/)
  [ "${#parts[@]}" -gt 0 ] || { echo "no BD TOPO partition in $src" >&2; exit 1; }
done
for region in "$NVME"/bdtopo/regions/*/; do
  region=${region%/}
  if [[ " $BDTOPO_REGIONS " != *" ${region##*/} "* ]]; then rm -rf "$region"; fi
done
for region in $BDTOPO_REGIONS; do
  mkdir -p "$NVME/bdtopo/regions/$region"
  rsync -a --delete "$DS/bdtopo/$region/troncon/" "$NVME/bdtopo/regions/$region/"
done
# built beside troncon/ then swapped in: a job already training on this node keeps its files
next=$NVME/bdtopo/troncon.$SLURM_JOB_ID
rm -rf "$next" && mkdir -p "$next"
for region in $BDTOPO_REGIONS; do
  for f in "$NVME/bdtopo/regions/$region"/dept=*/*.parquet; do
    part=${f%/*}
    mkdir -p "$next/${part##*/}"
    ln "$f" "$next/${part##*/}/${region}__${f##*/}"
  done
done
if [ -e "$NVME/bdtopo/troncon" ]; then mv "$NVME/bdtopo/troncon" "$NVME/bdtopo/troncon.old.$SLURM_JOB_ID"; fi
mv "$next" "$NVME/bdtopo/troncon"
rm -rf "$NVME/bdtopo/troncon.old.$SLURM_JOB_ID"
shopt -u nullglob
echo "$(hostname): BD TOPO regions $BDTOPO_REGIONS"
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

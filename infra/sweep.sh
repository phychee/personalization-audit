#!/usr/bin/env bash
# Run one stage for every (method, seed) on a dataset, sequentially. Skips finished runs,
# so a relaunch after a crash resumes where it stopped.
#
#   infra/sweep.sh train pets "shared_bt icl plus_untrained vpl" "0 1 2"
set -uo pipefail
stage="$1"; dataset="$2"; methods="$3"; seeds="$4"; shift 4
for m in $methods; do
  for s in $seeds; do
    out="outputs/${stage}/${dataset}/${m}/seed${s}"
    if [ -f "$out/meta.json" ] && grep -q '"status": "finished"' "$out/meta.json"; then
      echo "skip $out (finished)"; continue
    fi
    echo "=== $stage $dataset $m seed $s ==="
    python "scripts/${stage}.py" --dataset "$dataset" --method "$m" --seed "$s" "$@" \
      || echo "!!! FAILED: $stage $dataset $m $s"   # keep going; grep the log for FAILED
  done
done

#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
arm=${ARM:-v5}
tag=
if [[ "$arm" != "v5" ]]; then tag="${arm}-"; fi
for sc in "$@"; do
  echo "$sc started $(date -u)" 
  "$py" -u "$b/code/train5.py" "$sc" "$arm" > "$b/logs/train-${tag}$sc.log" 2>&1 || { tail -c 1800 "$b/logs/train-${tag}$sc.log"; exit 1; }
  echo "$sc trained $(date -u)"
done

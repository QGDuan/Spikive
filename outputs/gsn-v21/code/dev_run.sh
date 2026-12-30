#!/usr/bin/env bash
set -e
source "$(dirname "$0")/devenv.sh"
SPLIT=$1
NOTE=$2
shift 2
for n in 0 1; do
    "$PY" -Bu code/replay.py "$SPLIT" "$NOTE" "$n" 2 "$@" >logs/"$SPLIT-$NOTE-$n".log 2>&1 &
    jobs21[$n]=$!
done
wait "${jobs21[0]}" || exit 1
wait "${jobs21[1]}" || exit 1
"$PY" -Bu code/replay.py "$SPLIT" "$NOTE" -1 2 |tee logs/"$SPLIT-$NOTE".log

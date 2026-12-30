#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
cd "$b"
for sc in "$@";do
 if ! [ -f "checkpoints/retain/$sc.zip" ];then bash code/uniform.sh "$sc" retain;fi
 "$py" -u code/shared5_eval.py "$sc" retain
done

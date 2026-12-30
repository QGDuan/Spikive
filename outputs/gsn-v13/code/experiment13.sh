#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
train=$1;shift
if [ "$train" != - ];then "$py" -Bu "code/$train.py" "$@"; unset BANK13; fi
tags=()
for item in "$@"; do tags+=("W12$item"); done
bash code/run12.sh candidates13 "${tags[@]}"

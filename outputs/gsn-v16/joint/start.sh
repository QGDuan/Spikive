#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/../render/env.sh"
export R=/dev/shm/gsn16/dc TMPDIR=/dev/shm/gsn16/dc/tmp
mkdir -p "$TMPDIR"
cd ../joint
"$PY" -Bu structural16.py >logs/training.log 2>&1

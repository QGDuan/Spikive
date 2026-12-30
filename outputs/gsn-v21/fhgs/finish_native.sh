#!/usr/bin/env bash
# Run only after the native21.py job has written the final metadata.
set -eo pipefail
source "$(dirname "$0")/env.sh"
test -s "$R/native/scan97_sam1.json"
sha256sum --quiet --check native/lock.sha256
sha256sum --quiet --check native/projection.lock
if [ ! -s "$R/projection/scan97/sam1.u16.npy" ]; then
    "$PY" -Bu projection21.py >logs/projection.log 2>&1
fi
"$PY" -Bu native_archive.py Protected15 --pack >logs/pack15.log 2>&1
"$PY" -Bu native_archive.py Protected30 --pack >logs/pack30.log 2>&1
"$PY" -Bu native_archive.py Projected30 --pack >logs/packProj.log 2>&1
"$PY" -Bu native_frames.py >logs/native_frames.log 2>&1
"$PY" -Bu native_audit21.py --save >logs/native_audit.log 2>&1
"$PY" -Bu cold21.py native >logs/cold_native.log 2>&1
"$PY" -Bu plots21.py --native >logs/plots.log 2>&1

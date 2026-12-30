#!/usr/bin/env bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
code=$(cd -- "$(dirname -- "$0")" && pwd)
py=${PYTHON:-"$PYTHON"}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$code:$code/frozen:$SPIKIVE_PROJECT"
for s in truck garden room bonsai horse lounge;do
    if [ ! -s "scenes/$s/scene/gs_model/gs_1500.ply" ];then
        echo "fit $s"
        "$py" -u "$code/frozen/more_train.py" "scenes/$s" >"$s.train.log" 2>&1
    fi
    if [ ! -s "scenes/$s/models/features.npz" ];then
        echo "graph $s"
        "$py" -u "$code/learn.py" "scenes/$s" >"$s.learn.log" 2>&1
    fi
    echo "ok $s"
done

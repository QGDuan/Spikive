#!/usr/bin/env bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR=$PWD/work/tmp
py="$PYTHON"
project_stage(){
    export GSN_CHECKPOINT="$1"
    args=()
    if [[ "$1" != long8 ]];then args=(--extra);fi
    for arm in Adaptive W14;do
        if [[ "$arm" == W14 ]];then args+=(--w14);fi
        taskset -c 6 "$py" -Bu upgrade/code/click.py "${args[@]}"
    done
    bash code/gpu.sh upgrade/code/compare.py
}
bash code/gpu.sh upgrade/code/compare.py
for stage in long8 at5500 long;do
    project_stage "$stage"
done
if [[ "${1:-}" == --follow ]];then
    n=0
    while [[ $n -lt 180 ]];do
        for stage in at5500 long long8;do
            got=$(find "upgrade/$stage" -name metrics.json |wc -l)
            paired=$(find "upgrade/metrics/paired/$stage" -name '*.csv' |wc -l)
            if [[ $paired -lt $((2*got)) ]];then project_stage "$stage";fi
        done
        if [[ $(find upgrade/metrics/paired/ -name '*.csv' |wc -l) == 152 ]];then echo 'All 152 paired fields validated.';exit 0;fi
        sleep 18
        n=$((n+1))
    done
    exit 1
fi

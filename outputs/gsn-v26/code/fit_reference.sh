#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
set -euo pipefail
cd "$(dirname "$0")/.."
export SPIKIVE_ARCHIVE="$(dirname "$PWD")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/work/tmp" XDG_CACHE_HOME="$PWD/work/cache" CUDA_CACHE_PATH="$PWD/work/cuda"
export LD_LIBRARY_PATH="$SPIKIVE_DATA/gsn-v24/work/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
P="$PYTHON"
test ! -f metrics/base_time.tsv
printf 'step\twall\tuser_s\tsystem_s\tmaxrss_kb\tstatus\n' > metrics/base_time.tsv
stage(){
 local name="$1"
 shift
 /usr/bin/time -a -o metrics/base_time.tsv -f "$name"'\t%e\t%U\t%S\t%M\t%x' "$P" -Bu "$@" >"logs/$name.log" 2>&1
 tail -1 metrics/base_time.tsv
}
stage V24Receiver ref24/code/gates.py
stage V24Field ref24/code/pool.py
stage V24Response ref24/code/fit.py
stage V25Field code/native.py
stage V25Address code/complete.py --native
stage V25Receiver code/receiver.py --native

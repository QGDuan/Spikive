#!/bin/bash
export N="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export D=/dev/shm/gsn19 H=/dev/shm/gsn18
source "$N/../gsn-v18/code/env.sh"
export R="$H/root" PYTHONPATH="$N/code:$Z/code:$X/code:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$N"/{models,logs,metrics/proof} "$D"/{tmp,fit,root}
cd "$N"

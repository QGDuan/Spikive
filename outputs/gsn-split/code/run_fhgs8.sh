#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh"
cd "$h"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_CACHE_PATH="$v/cuda" MPLCONFIGDIR="$v/mpl"
mkdir -p render/{runs,pictures}
tag=$1;shift
for sc in "$@";do
 if [[ "$tag" == raw ]];then arms=(rgb sam1 sam2 dinov3 radio);else arms=({sam1,sam2,dinov3,radio}_{input,refine});fi
 "$py" -u code/fhgs8.py "$sc" "${arms[@]}" >logs/fhgs_${tag}_$sc.log 2>&1
done

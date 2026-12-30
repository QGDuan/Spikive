export d="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export b="$d/../gsn-online" s=/dev/shm/gsn6
export GSN5_TMP=$s/scratch
source "$b/code/env5.sh"
export PYTHONPATH="$d/code:$PYTHONPATH" OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

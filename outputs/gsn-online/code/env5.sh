_gsn5="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_gsn5/../gsn-adaptive/code/env.sh"
export b="$_gsn5" GSN5_TMP="${GSN5_TMP:-/dev/shm/gsn5}" PYTHONPATH="$_gsn5/code:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p "$GSN5_TMP" "$b"/{metrics,logs,models,figures}
unset _gsn5

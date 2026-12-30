export UROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."&&pwd)"
source "$UROOT/../gsn-split/code/env8.sh"
export U11=/dev/shm/gsn11/root P11_TMP=/dev/shm/gsn11/root/up
export GSN7_TMP=/dev/shm/gsn10/general GSN6_TMP=$P11_TMP GSN5_TMP=$P11_TMP/scratch
export PYTHONPATH=$UROOT/code:$UROOT/../gsn-v10/code:$UROOT/../gsn-v9/code:$PYTHONPATH
export TMPDIR=$P11_TMP/tmp CUDA_CACHE_PATH=$P11_TMP/cuda MPLCONFIGDIR=$P11_TMP/mpl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p "$P11_TMP"/{tmp,cuda,mpl,ids,scratch,raw,masks,rays,features} "$UROOT"/{metrics,models/up11}
cd "$UROOT"

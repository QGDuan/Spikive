# Source in the research workspace. The extractor only needs the V10 feature environment.
export D311_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."&&pwd)"
source "$D311_ROOT/../gsn-split/code/env8.sh"
export D311="${D311:-/dev/shm/gsn11/dino11}"
export D311_RAYS="${D311_RAYS:-/dev/shm/gsn11/root/up/rays}"
export PYTHONPATH="$D311_ROOT/code:$D311_ROOT/../gsn-v10/code:$D311_ROOT/../gsn-v9/code:$PYTHONPATH"
export GSN7_TMP=/dev/shm/gsn10/general P11_TMP="$D311" U11="$D311"
export TMPDIR="$D311/tmp" CUDA_CACHE_PATH="$D311/cuda" MPLCONFIGDIR="$D311/mpl"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
mkdir -p "$D311"/{tmp,cuda,mpl,features}
cd "$D311_ROOT"

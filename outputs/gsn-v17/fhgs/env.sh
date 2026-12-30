export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
export F17="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OUT15="$(dirname "$(dirname "$F17")")" ROOT15="$(dirname "$(dirname "$(dirname "$F17")")")"
export RAM17=/dev/shm/gsn17 FBASE=/dev/shm/gsn17/fhgs
export PATH="$PATH" PY="$PYTHON"
export LD_LIBRARY_PATH="$ROOT15/work/nvlib/lib/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SPIKIVE_PROJECT/core/gsn_features:$SPIKIVE_PROJECT"
for sub in interactive/code/frozen interactive lab synapse rbf-pulse adaptive online joint features split v9 v10 v11 v12; do
 if [[ "$sub" = interactive/code/frozen ]];then export PYTHONPATH="$OUT15/gsn-$sub:$PYTHONPATH";else export PYTHONPATH="$OUT15/gsn-$sub/code:$PYTHONPATH";fi
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE
export R12="$FBASE" P11_TMP="$FBASE" U11="$FBASE" GSN7_TMP=/dev/shm/gsn10/general GSN6_TMP="$FBASE" GSN5_TMP="$FBASE/scratch"
export GSN7_SAM_HOME="$HOME/.cache/GaussianNeurons/sam" GSN7_IMAGE_ROOT="$HOME/.cache/GaussianNeurons/image_family" GSN7_SCALE=1 GSN7_SAM2_SIZE=large
export TMPDIR="$FBASE/tmp" CUDA_CACHE_PATH="$FBASE/cuda" MPLCONFIGDIR="$FBASE/mpl" XDG_CACHE_HOME="$FBASE/cache"
export TORCH_HOME="$FBASE/torch" HF_HOME="$FBASE/hf" D311="$FBASE/dino" D311_RAYS="$FBASE/rays" R4="$FBASE/radio" R4_OUTPUT_ROOT="$FBASE/radio"
mkdir -p "$FBASE"/{tmp,cuda,mpl,cache,torch,hf,dino,rays,radio,scratch} "$F17"/{metrics,logs}
cd "$F17"
export PYTHONPATH="$OUT15/gsn-v15/code:$OUT15/gsn-v14/scale:$OUT15/gsn-v15/history:$OUT15/gsn-v15/feature:$PYTHONPATH"
export R="$FBASE"

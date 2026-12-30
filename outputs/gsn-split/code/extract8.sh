#!/usr/bin/env bash
set -eu
split8="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$split8/../gsn-features/code/env7.sh"
export v=/dev/shm/gsn8
export PYTHONPATH="$split8/code:$PYTHONPATH" GSN7_TMP="$v" TMPDIR="$v" HF_HOME="$v/huggingface" TORCH_HOME="$v/torch" XDG_CACHE_HOME="$v/xdg" PIP_CACHE_DIR="$v/pip" CUDA_CACHE_PATH="$v/cuda" MPLCONFIGDIR="$v/mpl" PYTHONDONTWRITEBYTECODE=1
export GSN7_SCALE=1 GSN7_SAM2_SIZE=large
mkdir -p "$v" "$split8"/{metrics,logs}
cd "$split8"
if [[ "${BASH_SOURCE[0]}" == "$0" && "$#" -gt 0 ]]; then
  if [[ "$1" == native8* ]]; then export OMP_NUM_THREADS=1; fi
  "$py" -u "code/$1.py" "${@:2}"
fi

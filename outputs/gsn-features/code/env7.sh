export r="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export v=/dev/shm/gsn7
source "$r/../gsn-joint/code/env6.sh"
export PYTHONPATH="$r/code:$PYTHONPATH" HF_HOME="$v/huggingface" TORCH_HOME="$v/torch" XDG_CACHE_HOME="$v/xdg" PIP_CACHE_DIR="$v/pip" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$v"
if [[ -f "$HOME/.cache/GaussianNeurons/sam/sam2.1_hiera_large.pt" ]]; then
 export GSN7_SAM_HOME="${GSN7_SAM_HOME:-$HOME/.cache/GaussianNeurons/sam}"
fi
if [[ -f "$HOME/.cache/GaussianNeurons/image_family/C-RADIOv3-B/model.safetensors" ]]; then
 export GSN7_IMAGE_ROOT="${GSN7_IMAGE_ROOT:-$HOME/.cache/GaussianNeurons/image_family}"
fi

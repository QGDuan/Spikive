export V23="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$V23/../gsn-v22/code/env.sh"
export M="$V23" Y=/dev/shm/gsn23 PYTHONPATH="$V23/code:$PYTHONPATH"
mkdir -p "$Y"/{tmp,fit,dev,record}
export TMPDIR="$Y/tmp"
cd "$M"

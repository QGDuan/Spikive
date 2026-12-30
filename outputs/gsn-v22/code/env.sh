export V22="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$V22/../gsn-v21/code/env.sh"
export K="$V22" B=/dev/shm/gsn22 PYTHONPATH="$V22/code:$PYTHONPATH"
mkdir -p "$B"/{tmp,fit,dev,record} "$K"/{models,metrics/fits,metrics/proof,logs}
export TMPDIR="$B/tmp"
cd "$K"

export V21="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$V21/../gsn-v20/code/env.sh"
export J="$V21" L=/dev/shm/gsn21
export PYTHONPATH="$J/code:$PYTHONPATH"
mkdir -p "$L"/{tmp,fit,dev,record} "$J"/{models,metrics/fits,metrics/proof,logs}
cd "$J"

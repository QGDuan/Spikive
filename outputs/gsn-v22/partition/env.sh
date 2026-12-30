D22="$(cd "$(dirname "${BASH_SOURCE[0]}")"&&pwd)"
source "$D22/../fhgs/env.sh"
export PYTHONPATH="$HERE22:$PYTHONPATH"
cd "$D22"
mkdir -p /dev/shm/gsn22/partition
export TMPDIR=/dev/shm/gsn22/partition

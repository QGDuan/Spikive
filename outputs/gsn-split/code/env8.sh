export h="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$h/../gsn-features/code/env7.sh"
export v=/dev/shm/gsn8 GSN7_TMP=/dev/shm/gsn8 GSN6_TMP=/dev/shm/gsn8 GSN5_TMP=/dev/shm/gsn8/scratch
export PYTHONPATH="$h/code:$PYTHONPATH" TMPDIR=$v/tmp OMP_NUM_THREADS=4
mkdir -p "$v"/{scratch,tmp,pred} "$h"/{models,metrics,logs,eval,web}

#!/bin/bash
set -eo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
(
  source "$dir/../code/env.sh"
  "$PY" -B - <<'PY'
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['X'])/'code'))
from archive16 import restore,SCENES,FIELDS
for sc in SCENES:
    for t in FIELDS:
        r=restore(sc,t,Path('/dev/shm/gsn17/ply'))
        print(sc,t,r['n'],r['ply_sha'])
PY
) > "$dir/logs/restore.log" 2>&1 &
pid=$!
source "$dir/../fhgs/env.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$dir"
for t in sam1 sam2 dinov3 radio; do
 "$PY" -Bu - "$t" <<'PY'
import frozen15,sys
from pathlib import Path
frozen15.here=Path.cwd()
frozen15.extract(sys.argv[1],['train'],frozen15.scenes)
PY
done
wait "$pid"

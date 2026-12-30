#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
node "$X/code/origins16.cjs" scan97 scan24 room bonsai lounge horse garden truck >logs/origins.log 2>&1 &
orig=$!
"$PY" -Bu - <<'PY'
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['X'])/'code'))
from archive16 import restore,SCENES,FIELDS
for sc in SCENES:
    for t in FIELDS:
        r=restore(sc,t,Path('/dev/shm/gsn18/ply'))
        print(sc,t,r['n'],r['ply_sha'])
PY
wait "$orig"

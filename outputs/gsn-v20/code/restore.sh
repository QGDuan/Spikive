#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/../../gsn-v19/code/env.sh"
node "$X/code/origins16.cjs" scan97 scan24 room bonsai lounge horse garden truck >"$P"/outputs/gsn-v20/logs/origins.log 2>&1 &
orig=$!
"$PY" -Bu - <<'PY'
from archive16 import restore,SCENES,FIELDS
from pathlib import Path
for s in SCENES:
    for t in FIELDS:
        r=restore(s,t,Path('/dev/shm/gsn18/ply'))
        print(s,t,r['n'],r['ply_sha'])
PY
wait "$orig"

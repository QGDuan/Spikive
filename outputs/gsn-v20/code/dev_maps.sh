#!/bin/bash
set -eo pipefail
export V20="$(cd "$(dirname "$0")/.." && pwd)"
source "$V20/../gsn-v19/eval/env.sh"
"$PY" -Bu - <<'PY'
import repick19 as u
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
u.HERE=Path(os.environ['V20'])/'metrics/development'
(u.HERE/'proof').mkdir(parents=True,exist_ok=True)
u.FUN=u.dtu_scene.build(u.R/'bin')
with ProcessPoolExecutor(6,mp_context=u.mp.get_context('fork'))as pool:
    list(pool.map(u.pick,[(s,t,'U16') for s in u.SCENES for t in u.TEACHERS]))
PY

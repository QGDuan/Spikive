#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/teacher.sh"
for teacher in dinov3 radio sam1 sam2; do
    if [[ "$teacher" == sam* ]]; then
        "$F15PY" -Bu - "$teacher" <<'PY'
from pathlib import Path
import os
p=Path(os.environ['OUT15'])/'gsn-v15/feature/stimulus15.py'
s=p.read_text().replace('read(Path("metrics") /', 'read(p15.parent / "metrics" /')
p15=p
exec(compile(s,str(p),'exec'))
PY
    else
        "$F15PY" -Bu - "$teacher" <<'PY'
from pathlib import Path
import os,sys
p=Path(os.environ['OUT15'])/'gsn-v15/feature/frozen15.py'
sys.path.insert(0,str(p.parent));import frozen15
frozen15.here=Path.cwd()
frozen15.extract(sys.argv[1],['train'],frozen15.scenes)
PY
    fi
    echo "$teacher" complete
done

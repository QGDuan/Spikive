#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
node "$B13/boundary/graph.cjs" >/dev/null
"$py" -B trace14.py prepare | xargs -P3 -n2 node trace14.cjs >trace.log
"$py" -B trace14.py report | tee old_diagnosis.txt

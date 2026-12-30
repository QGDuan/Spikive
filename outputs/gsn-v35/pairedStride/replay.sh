#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash run.sh preflight.py > preflight.log
bash run.sh decode.py > decode.log
bash run.sh render.py > render.log
bash run.sh aggregate.py > aggregate.log
cat aggregate.log

#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock13.sha256)"
bash code/run12.sh deployed12 W13Same W13Fixed W13Near W13NoSH >logs/ablation13.log 2>&1
python3 code/results13.py W12 W13 W13Same W13Fixed W13Near W13NoSH

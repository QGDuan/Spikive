#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export V12="${V12:-${PWD%/gsn-v13/render}/gsn-v12/ray}"
export T13="${T13:-/dev/shm/gsn13/render}"
mkdir -p metrics "$T13/new"
bash stage.sh
node tables.cjs
node testmotion.cjs
node stress.cjs
node profile.cjs
export SCENES='scan97 scan24 horse garden truck bonsai room lounge'
SAVE=metrics/desktop.json TEACHERS='sam1 sam2 dinov3 radio' HC=16 MEM=8 node bench.cjs
SAVE=metrics/compact.json TEACHERS='radio' MOBILE=1 HC=4 MEM=4 node bench.cjs
SAVE=metrics/single.json TEACHERS='dinov3' MOBILE=1 HC=4 MEM=2 node bench.cjs
SAVE=metrics/unsupported.json TEACHERS='sam1' NONESTED=1 CASES=1 node bench.cjs
python3 summarize.py
sha256sum --quiet -c metrics/checksums.sha256

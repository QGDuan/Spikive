#!/bin/bash
set -e
cd "$(dirname "$0")/.."
export PORT=${PORT:-18814}
for i in {1..150};do
 if [ -s metrics/qa12_targets.json ] && [ -s metrics/qa12_events_targets.json ];then break;fi
 sleep 1
done
test -s metrics/qa12_targets.json
bash code/check_web14.sh web &
pid=$!
bash code/check_web14.sh native export race frames
wait "$pid"

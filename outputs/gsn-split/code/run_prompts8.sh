#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
export GSN8_BLOCKED=1
for m in sam1_prompt sam2_prompt;do
 (for sc in horse garden room scan97 truck lounge bonsai scan24;do while [[ ! -e "$v/prompt/${m%_prompt}/$sc.ready" ]];do sleep 3;done;done
 "$py" -u code/learn8.py "$m" >logs/learn_$m.log 2>&1
 "$py" -u code/stop8.py "$m" >logs/stop_$m.log 2>&1
 "$py" -u code/predict8.py "$m" >logs/predict_$m.log 2>&1) &
done;wait

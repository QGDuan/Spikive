#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
for m in live sam1 sam2; do "$py" -u code/conditional_fit8.py $m >logs/cascade_$m.log 2>&1 & done;wait
for m in dinov3 radio; do "$py" -u code/conditional_fit8.py $m >logs/cascade_$m.log 2>&1 & done;wait
bash code/queue8.sh cascade {live,sam1,sam2,dinov3,radio}_cascade

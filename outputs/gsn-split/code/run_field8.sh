#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
thread(){
 local m=$1 native=$2
 local tag=${m}_refine suffix=${m}_refine
 if [[ "$native" == native ]];then suffix=${suffix}_native;fi
 if [[ ! -s models/$suffix/selector.json ]];then "$py" -u code/learn8.py "$tag" "$native" >logs/learn_$suffix.log 2>&1;fi
 if [[ ! -s models/$suffix/stop.json ]];then "$py" -u code/stop8.py "$tag" "$native" >logs/stop_$suffix.log 2>&1;fi
 "$py" -u code/predict8.py "$tag" "$native" >logs/predict_$suffix.log 2>&1
}
for branch in shared native;do
 for m in sam1 sam2 dinov3 radio;do thread "$m" "$branch" & done;wait
 python3 code/clean_fit8.py >>logs/cleanup.log
done

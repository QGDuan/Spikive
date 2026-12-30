#!/bin/bash
set -eu
source "$(dirname "$0")/env8.sh";cd "$h"
for m in "$@";do
 s=${m%_native};flag='shared'; if [[ "$s" != "$m" ]];then flag=native;fi
 (while ! test -s models/$m/selector.json || ! test -s models/$m/stop.json;do sleep 4;done; "$py" -u code/conditional8.py "$s" "$flag" >logs/gate_$m.log 2>&1) &
done;wait

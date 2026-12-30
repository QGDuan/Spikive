#!/bin/bash
set -e
cd "$(dirname "$0")/.."
source code/env.sh
case "$1" in
  train) if [[ -n "$2" ]] && [[ ! -f "metrics/${2}_${3}_train.json" ]];then "$PY" -Bu code/resume15.py "$2" "$3" >>logs/train.log 2>&1;fi
         exec "$PY" -Bu code/train15.py >>logs/train.log 2>&1;;
  *) exec "$PY" -Bu "code/${1}15.py" >>"logs/${1}.log" 2>&1;;
esac

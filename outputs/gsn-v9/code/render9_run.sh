#!/bin/bash
set -eu
source "$(dirname "$0")/render9_env.sh"
cd "$r9"
name=$1
shift
"$py" -Bu code/render9_train.py --scenes horse,room,lounge,scan24 "$@" >logs/render9_${name}_a.log 2>&1 & a=$!
"$py" -Bu code/render9_train.py --scenes garden,scan97,truck,bonsai "$@" >logs/render9_${name}_b.log 2>&1 & b=$!
err=0
wait "$a" || err=$?
wait "$b" || err=$?
exit "$err"

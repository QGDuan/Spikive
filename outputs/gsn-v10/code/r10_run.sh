#!/bin/bash
set -eu
source "$(dirname "$0")/r10_env.sh"
cd "$r10"
stage=$1
shift
"$py" -Bu code/r10_train.py --scenes horse,room,lounge,scan24 "$@" >logs/r10_${stage}_a.log 2>&1 & a=$!
"$py" -Bu code/r10_train.py --scenes garden,scan97,truck,bonsai "$@" >logs/r10_${stage}_b.log 2>&1 & b=$!
ret=0
wait "$a" || ret=$?
wait "$b" || ret=$?
exit "$ret"

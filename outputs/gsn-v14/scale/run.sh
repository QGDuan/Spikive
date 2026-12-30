#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
node "$B13/boundary/graph.cjs"
case "$1" in
    first) shift;test $# -gt 0||set -- sodds srelate speer sbridge sfield sretain; "$py" -Bu scale14.py "$@";;
    second) shift;test $# -gt 0||set -- srisk sscale sagree sposterior smix srival salias sresolve; "$py" -Bu predict14.py "$@";;
    third) shift;test $# -gt 0||set -- sprotected sreliable shard sbalanced stype sfirm sboost; "$py" -Bu contrast14.py "$@";;
    fourth) shift;test $# -gt 0||set -- scharge spressure senergy ssplit sreal sunit ssustain; "$py" -Bu activity14.py "$@";;
    *) echo "Unknown recipe" >&2;exit 2;;
esac

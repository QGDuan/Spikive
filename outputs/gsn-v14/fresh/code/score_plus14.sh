#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env14.sh"
rev=$1
test "$(node code/lock14.cjs "$rev" "$2")" = "$(cat "logs/V$rev.lock")"
for sec in planning inference projection baselines design edges;do sha256sum --quiet -c logs/$sec.sha256;done
nice -n 10 "$py" -B -u code/edge14_collect.py "$rev"

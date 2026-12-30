#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env13.sh"
rev=$1
[[ "$rev" == 12 || "$rev" == 13 ]]
test "$(node code/lock13.cjs "$rev")" = "$(cat "logs/V$rev.lock")"
nice -n 10 "$py" -B -u code/fresh13_rgb.py "$rev"

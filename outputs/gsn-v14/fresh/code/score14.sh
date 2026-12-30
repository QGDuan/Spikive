#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env14.sh"
rev=$1
test "$(node code/lock14.cjs "$rev" "$2")" = "$(cat "logs/V$rev.lock")"
sha256sum --quiet -c logs/planning.sha256
sha256sum --quiet -c logs/inference.sha256
sha256sum --quiet -c logs/projection.sha256
nice -n 10 "$py" -B -u code/fresh14_rgb.py "$rev"

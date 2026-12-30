#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
export P11_SITE=1 P11_FINAL=1
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai | xargs -P5 -I@ node code/spikebench11.cjs @ "$@"
"$py" -Bu code/p11eval.py "$@"

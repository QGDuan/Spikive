#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
for name in A B C D E;do
 test "$(node fresh/code/lock14.cjs "14$name" "$R12/$name/ray")" = "$(cat "logs/lock14$name.sha256")"
done
JOBS12=4 EVAL12=edge14 bash code/bench14.sh ablate14 W14A W14B W14C W14D W14E

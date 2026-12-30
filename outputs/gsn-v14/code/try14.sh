#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
tags=();for s in "$@";do tags+=("W14$s");done
bash code/bench14.sh variants14 "${tags[@]}"

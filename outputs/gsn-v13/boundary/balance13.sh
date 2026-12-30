#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
node graph.cjs
"$py" -Bu balance13.py "$@"

#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"/..
source feature/env.sh
cd "$F15"/..
"$F15PY" -Bu code/cache15.py "$@"

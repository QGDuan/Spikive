#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/../env18.sh"
export PYTHONPATH="$L18/../rgb:$L18/../../gsn-v15/code:$PYTHONPATH"
mkdir -p "$LEARN18/overlap"
g++ -std=c++17 -O3 -ffp-contract=off -march=native -shared -fPIC overlap/edge18.cc -o "$LEARN18/overlap/edge18.tmp"
mv "$LEARN18/overlap/edge18.tmp" "$LEARN18/overlap/edge18.so"
exec "$PY" -Bu overlap/make18.py "$@"

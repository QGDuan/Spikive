#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env18.sh"
test -s ../receipts/clean.txt && test -s ../receipts/ply.txt
g++ -std=c++17 -O3 -ffp-contract=off -march=native -shared -fPIC assign18.cc -o "$LEARN18/assign.so.tmp"
mv "$LEARN18/assign.so.tmp" "$LEARN18/assign.so"
exec "$PY" -Bu learn18.py "$@"

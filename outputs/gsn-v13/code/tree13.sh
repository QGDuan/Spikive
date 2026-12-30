#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
export SELF12_ROOT="$R12/tree" SELF12_PHYSICAL="$P11_TMP"
mkdir -p "$SELF12_ROOT"
g++ -O3 -std=c++17 -fPIC -shared -march=native code/self12_tree.cc -o "$SELF12_ROOT/tree.so"
SEL_JOBS=5 "$py" -Bu code/tree13.py A B

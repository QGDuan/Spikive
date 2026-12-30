#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export TMPDIR=/dev/shm/gsn18/robot
mkdir -p "$TMPDIR"
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -ffp-contract=off -fPIC -shared -DNAPI_VERSION=8 -I/usr/include/node picker.cpp -o picker.node.part
mv picker.node.part picker.node

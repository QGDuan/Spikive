#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work models/links metrics predictions logs eval
g++ -std=c++17 -O3 -march=native -fPIC -shared code/upstream/self12_tree.cc -o work/tree.so
g++ -O3 -std=c++17 -Wall -Wextra -ffp-contract=off -fPIC -shared -DNAPI_VERSION=8 -I/usr/include/node code/upstream/picker.cpp -o work/picker.node

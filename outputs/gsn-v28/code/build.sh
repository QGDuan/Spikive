#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
g++ -O3 -Wall -fPIC -shared -march=native -std=c++17 -ffp-contract=fast code/step.cpp -o work/step.so

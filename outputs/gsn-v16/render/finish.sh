#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
for stage in train.json fixed.json rerender.csv; do
    while [ "$(find metrics -maxdepth 1 -name "*_$stage" -type f | wc -l)" -lt 32 ]; do sleep 5; done
done
while [ "$(find images -maxdepth 1 -name '*.csv' -type f | wc -l)" -lt 8 ]; do sleep 5; done
"$PY" -Bu summary16.py
"$PY" -Bu audit16.py
"$PY" -Bu report16.py

#!/usr/bin/env bash
# Rebuild only after every scene has both cold starts.
set -eu
cd "$(dirname "$0")"/..
python3 code/renderpage6.py
python3 code/renderpage6_audit.py
node code/renderpage6_test.cjs --final

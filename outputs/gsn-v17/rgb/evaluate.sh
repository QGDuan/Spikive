#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
sha256sum -c eval.sha256
"$PY" -Bu eval17.py >logs/eval.log 2>&1

#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
exec "$PY" -B export19.py "$@"

#!/usr/bin/env bash
set -eo pipefail
src=$(cd "$(dirname "$0")" && pwd)
source "$src/../code/env.sh"
exec "$PY" -Bu "$src/session.py" "$@"

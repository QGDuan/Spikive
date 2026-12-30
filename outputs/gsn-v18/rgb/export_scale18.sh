#!/usr/bin/env bash
set -eo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
old="$PWD"; source "$dir/env.sh"; cd "$old"
exec "$PY" -B "$dir/export_scale18.py" "$@"

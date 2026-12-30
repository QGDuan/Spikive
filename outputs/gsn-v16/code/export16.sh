#!/usr/bin/env bash
set -eo pipefail
case "$0" in
  /*) dir="$(dirname "$0")";;
  *) dir="$(pwd)/$(dirname "$0")";;
esac
old="$PWD"; source "$dir/env.sh"
cd "$old"
exec "$PY" -B "$dir/export16.py" "$@"

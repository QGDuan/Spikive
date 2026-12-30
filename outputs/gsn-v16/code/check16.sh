#!/bin/bash
export SPIKIVE_ROOT="${SPIKIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
export SPIKIVE_PROJECT="${SPIKIVE_PROJECT:-$SPIKIVE_ROOT/fhgs}"
export SPIKIVE_DATA="${SPIKIVE_DATA:-$SPIKIVE_ROOT/data}"
export PYTHON="${PYTHON:-python3}"
# Recheck full published, frozen inputs and results after scratch cleanup.
set -eo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
py="$PYTHON"
if [[ -e evidence.sha256 ]];then sha256sum --quiet -c evidence.sha256;fi
"$py" -B eval/offline16.py
work="$(mktemp -d /dev/shm/v16-verify.XXXXXXXX)"
trap 'rmdir "$work"' EXIT
export R="$work"
"$py" -B code/archive16.py check
"$py" -B code/offline16.py

#!/usr/bin/env bash
# Optional full-frame run in a FRESH working copy. Requires native CUDA setup
# and the 32 restored U16 inputs, with a suitable archive volume if --save.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ -z "${1:-}" ]]; then echo "Usage $0 NEW_OUTPUT_DIRECTORY [--save]" >&2; exit 2; fi
destination=$(realpath -m "$1")
shift
if test -e "$destination"; then echo "Output exists" >&2; exit 2; fi
mkdir -p "$destination"
set +u
source "$here/env.sh"
for field in sam1 sam2 dinov3 radio; do
    # Verify the exact 15 self-model inputs for all scenes. TEMP is a fresh
    # external folder. Teacher grids are detached before scene updates.
    bash "$here/grids.sh" train "$field" >"$destination/${field}_grids.log" 2>&1
    "$PY" -Bu native30.py --teacher "$field" --measure --dest "$destination/growth" "$@" >"$destination/${field}_growth.log" 2>&1
    "$PY" -Bu native30.py --teacher "$field" --measure --dest "$destination/fixed" --fixed "$@" >"$destination/${field}_fixed.log" 2>&1
done

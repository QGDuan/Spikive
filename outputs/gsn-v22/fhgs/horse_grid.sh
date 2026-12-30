#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$HERE22/horse/metrics"
# Keep the original 120-view input audit untouched.
export SCENE20=horse
source <(sed '1,3d;s@^frozen15.here=Path.cwd()@frozen15.here=Path.cwd()/"horse"@' "$HERE22/grids.sh") train sam1

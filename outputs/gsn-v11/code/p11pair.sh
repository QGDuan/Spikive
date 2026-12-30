#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/p11.sh"
export P11_SITE=1 P11_REPLAY=1 P11_DECODER=$P11/code/p11release.js
mkdir -p "$P11_TMP/release"
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai | xargs -P3 -I@ node code/p11bench.cjs @ U0twice W11twice

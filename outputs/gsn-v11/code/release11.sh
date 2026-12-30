#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/u11.sh"
export P11_SITE=1 P11_FINAL=1
mkdir -p "$P11_TMP/release" metrics/p11_ids
function playback_release_11() {
 printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai | xargs -P5 -I@ node code/releasebench11.cjs @ U0release W11release
}
playback_release_11
"$py" -Bu code/p11eval.py U0release W11release
cp "$P11_TMP"/ids/*_{U0,W11}release.npz metrics/p11_ids
export P11_REPLAY=1
playback_release_11
"$py" -Bu code/p11receipt.py release
"$py" -Bu code/a11_retention.py U0release W11release

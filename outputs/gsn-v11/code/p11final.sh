#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/p11.sh"
export P11_SITE=1 P11_REPLAY=1 P11_DECODER=$P11/code/p11bidirect.js P11_FINAL=1
mkdir -p "$P11_TMP/release" metrics/p11_ids
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai | xargs -P3 -I@ node code/p11bench.cjs @ U0symmetric W11symmetric
cp "$P11_TMP"/ids/*_{U0,W11}symmetric.npz metrics/p11_ids
"$py" -Bu code/p11receipt.py symmetric

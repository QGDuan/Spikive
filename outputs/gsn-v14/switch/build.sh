#!/usr/bin/env bash
set -euo pipefail
: "${R:?Set R to a test directory}" "${V:?Set V to the V13 release directory}"
D=$R/${1:-test}
mkdir -p "$D"
for p in "$V"/ray/*;do
 if [[ -d "$p" ]];then ln -sfn "$p" "$D/";else cp "$p" "$D/";fi
done
python3 apply.py "$D"
node --check "$D"/decode12.js
node --check "$D"/play12.js

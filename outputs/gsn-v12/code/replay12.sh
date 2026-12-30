#!/usr/bin/env bash
# Re-export from learned W and verify every byte, without changing the public snapshot.
set -eo pipefail
source "$(dirname "$0")/env12.sh"
python3 code/weights12.py restore
export RAY12="$R12/repack"
"$py" -Bu code/pack12.py linked8 odds 255
python3 code/build12.py
diff -qr "$RAY12" ray
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock12.sha256)"
echo "Exact release restored and verified."

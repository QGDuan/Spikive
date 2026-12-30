#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
cd "$b"
export OMP_WAIT_POLICY=PASSIVE
sc="$1"
arm=${2:-uniform}
ARM="$arm" bash code/train5.sh "$sc"
for stage in contacts graph eval; do
 echo "$sc $stage $(date -u)"
 "$py" -u code/stage5.py "$stage" "$arm" "$sc" > "logs/$stage-$arm-$sc.log" 2>&1
done
"$py" -u code/aligned5.py "$sc" "$arm" > "logs/aligned-$arm-$sc.log" 2>&1
"$py" -u code/archive5.py pack "$arm" "$sc"
echo "$sc $arm done $(date -u)"

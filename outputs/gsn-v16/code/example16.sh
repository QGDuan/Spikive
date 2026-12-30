#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
out="$PWD/examples"
for teacher in sam1 sam2 dinov3 radio;do
    bash code/click16.sh scan97 "$teacher" 23 591 373 --out "$out"
done
bash code/click16.sh garden sam1 31 441 359 --out "$out"
bash code/click16.sh horse dinov3 68 470 192 --out "$out"

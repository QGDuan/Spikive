#!/usr/bin/env bash
# Verify the summary locally, or reproduce in a NEW sibling directory.
# Example: bash code/r10_replay.sh --new gsn-v10-rerun
set -eo pipefail
origin="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$#" -eq 0 ]];then
    source "$origin/code/r10_env.sh"
    cd "$origin"
    "$py" -Bu code/r10_metrics.py --strict
    "$py" -Bu code/r10_final.py
    exit 0
fi
if [[ "$#" -ne 2 || "$1" != --new || ! "$2" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]];then
    echo 'Usage: bash code/r10_replay.sh [--new NAME_OF_NEW_SIBLING]' >&2
    exit 2
fi
dest="$(dirname "$origin")/$2"
mkdir "$dest"
mkdir "$dest/code"
cp "$origin"/code/r10*.{py,sh} "$dest/code/"
cd "$dest"
source code/r10_env.sh
run(){
    echo "Running $*"
    "$py" -Bu "code/r10_$1.py" "${@:2}"
}
run audit
run photos
for t in sam1 sam2 dinov3 radio;do run extract "$t";done
bash code/r10_run.sh warm --methods warm
run guard
bash code/r10_run.sh rgb --methods rgb
bash code/r10_run.sh full --methods sam1,sam2,dinov3,radio
run causal
run independent
run eval
run eval --methods rgb,safe_rgb,v9d_sam1,v9d_sam2,v9d_dinov3,v9d_radio
run eval --methods sam1,safe_sam1,sam2,safe_sam2,dinov3,safe_dinov3,radio,safe_radio
run verify
for t in sam1 sam2 dinov3 radio;do R10_ASSESSMENT=1 run extract "$t";done
run semantic
run sky
run cold
run cold_guide
run coldpack stage
run ablate
run metrics --strict
run figures
run final

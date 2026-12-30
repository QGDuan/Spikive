#!/bin/bash
set -e
source "$(dirname "$0")/env.sh"
arms=(RadialJoint RadialHarmonic RadialGeometric RadialHarmonic_bayes RadialGeometric_bayes)
"$PY" -Bu code/infer21.py check RadialHarmonic --jobs 8 > logs/radial-check.log 2>&1
for split in legacy primary;do
 bash code/dev_run.sh "$split" radial "${arms[@]}" >logs/"$split"-radial-out.log 2>&1 &
 "$PY" -Bu code/infer21.py "$split" "${arms[@]}" --jobs 8 >logs/"$split"-radial.log 2>&1
done
wait

#!/bin/bash
# Run after the trust job. Isolated masks/features are never consumed by training.
set -eu
source "$(dirname "$0")/render9_env.sh"
cd "$r9"
holdout(){
  RENDER9_ASSESSMENT=1 "$py" -Bu code/render9_extract.py "$1" >logs/render9_eval_"$1".log 2>&1
}
for name in dinov3 radio; do
  if ! test -s "$tmp9"/assessment/"$name"/READY; then holdout "$name";fi
done
holdout sam1 & a=$!
holdout sam2 & b=$!
wait "$a"
wait "$b"
bash code/render9_run.sh isolates --teachers sam1,sam2,dinov3,radio --modes rawlocal,direction --cache
"$py" -Bu code/render9_results.py > logs/render9_results.log 2>&1
"$py" -Bu code/render9_paired.py > logs/render9_paired.log 2>&1
"$py" -Bu code/render9_assess.py > logs/render9_assess.log 2>&1 & a=$!
"$py" -Bu code/render9_reload.py > logs/render9_reload.log 2>&1 & b=$!
ret=0
wait "$a" || ret=$?
wait "$b" || ret=$?
exit "$ret"

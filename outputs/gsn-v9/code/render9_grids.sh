#!/bin/bash
set -eu
source "$(dirname "$0")/render9_env.sh"
cd "$r9"
pids=()
for name in sam1 sam2; do
  "$py" -uB code/render9_extract.py "$name" >logs/render9_extract_"$name".log 2>&1 &
  pids+=("$!")
done
stage(){
 local t="$1" s
 shift
 for s in "$@";do
   "$py" -uB code/render9_extract.py "$t" "$s" >logs/render9_extract_"$t"_"$s".log 2>&1
 done
}
stage dinov3 horse garden room scan97 truck lounge bonsai scan24 & pids+=("$!")
for pair in "horse scan97" "garden room" "truck scan24" "lounge bonsai";do
  stage radio $pair & pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
for name in dinov3 radio;do "$py" -uB code/render9_extract.py "$name" >logs/render9_extract_"$name".log 2>&1;done

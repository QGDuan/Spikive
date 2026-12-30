#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
for name in C D E;do
 case "$name" in
  C) arg=equal_flat_reciprocal_odds;;
  D) arg=equal_vary_reciprocal_odds_linear;;
  E) arg=equal_vary_base_native;;
 esac
 mkdir -p "$R12/$name";path="$R12/$name/ray";id=14$name
 if [ ! -d "$path" ];then cp -as "$Z12/ray" "$path";fi
 node code/build14.cjs "$path" "$arg"
 node --check "$path/decode12.js"
 sum=$(node fresh/code/lock14.cjs "$id" "$path")
 echo "$id $arg $path $sum"
 echo "$sum" >"logs/lock$id.sha256"
done

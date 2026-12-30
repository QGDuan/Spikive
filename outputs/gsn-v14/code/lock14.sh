#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
cfg="$1"
read -r soma time vote scale sh <<<"${cfg//_/ }"
test -n "$scale" && test -n "$soma"
for name in A B C D E Full;do
 case "$name" in
  A) arg=base;;
  B) arg="none_${time}_${vote}_${scale}";;
  C) arg="${soma}_flat_${vote}_${scale}";;
  D) arg="${cfg}_linear";;
  E) arg="${soma}_vary_base_native";;
  Full) arg="$cfg";;
 esac
 if [ "$name" = Full ];then
   path="$Z12/ray"; id=14
 else
   mkdir -p "$R12/$name";path="$R12/$name/ray";id=14$name
   if [ ! -d "$path" ];then cp -as "$Z12/ray" "$path";fi
 fi
 node code/build14.cjs "$path" "$arg"
 node --check "$path/decode12.js"
 sum=$(node fresh/code/lock14.cjs "$id" "$path")
 echo "$id $arg $path $sum"
 echo "$sum" >"logs/lock$id.sha256"
done

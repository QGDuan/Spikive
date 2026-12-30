#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
cd "$b"
export OMP_WAIT_POLICY=PASSIVE
for sc in room scan97 scan24;do
 while ! [ -f "checkpoints/uniform/$sc.zip" ];do
   if grep -q 'Traceback' logs/{train-,graph-,eval-,aligned-,contacts-}uniform-"$sc".log 2>/dev/null;then exit 1;fi
   sleep 4
 done
 if ! [ -f "metrics/uniform5_$sc.csv" ];then "$py" -u code/shared5_eval.py "$sc" uniform;fi
 "$py" -u code/clean_perf.py --uniform "$sc"
done
"$py" -u code/uniform5.py

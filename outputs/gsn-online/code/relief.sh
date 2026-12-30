#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env5.sh"
cd "$b"
export OMP_WAIT_POLICY=PASSIVE
for sc in "$@";do
 if [ -s "metrics/relief5_$sc.csv" ];then continue;fi
 if pgrep -f '^.*/bin/python -u code/paper5.py garden counter$' >/dev/null; then
   while pgrep -f '^.*/bin/python -u code/paper5.py garden counter$' >/dev/null;do sleep 3;done
 fi
 echo "$sc start $(date -u)"
 if ! [ -f "checkpoints/relief/$sc.zip" ];then
  if ! [ -f "$GSN5_TMP/relief/$sc/success.json" ];then ARM=relief bash code/train5.sh "$sc";fi
  for stage in contacts graph;do
   echo "$sc $stage $(date -u)"
   "$py" -u code/stage5.py "$stage" relief "$sc" >"logs/$stage-relief-$sc.log" 2>&1 || { tail -c 620 "logs/$stage-relief-$sc.log"; exit 1; }
  done
  GSN5_FIT_ONLY=1 "$py" -u code/aligned5.py "$sc" relief >"logs/aligned-relief-$sc.log" 2>&1 || { tail -c 620 "logs/aligned-relief-$sc.log";exit 1; }
  "$py" -u code/archive5.py pack relief "$sc"
 fi
 "$py" -u code/shared5_eval.py "$sc" relief
 echo "$sc done $(date -u)"
done

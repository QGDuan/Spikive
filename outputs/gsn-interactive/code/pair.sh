set -eu
for s in truck garden room;do
  until [ -s "scenes/$s/models/features.npz" ];do sleep 1;done
  for variant in raw repaired;do
    project="$repo"
    if [ "$variant" = repaired ];then project="$run/corrected";fi
    echo "$s $variant"
    if grep -q 'PAIRED OK' "$s.$variant.log" 2>/dev/null;then continue;fi
    PYTHONPATH="$project:$new/code:$new/code/frozen" "$py" -u "$new/code/paired.py" "$run" "$s" "$project" "$variant" > "$s.$variant.log" 2>&1
  done
done

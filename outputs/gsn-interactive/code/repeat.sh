#!/bin/bash
set -eu
for s in truck room garden;do
 for variant in raw_73 repaired_73;do
  project="$repo"
  if [ "$variant" = repaired_73 ];then project="$run/corrected";fi
  if grep -q 'PAIRED OK' "$s.$variant.log" 2>/dev/null;then continue;fi
  echo "$s $variant"
  PYTHONPATH="$project:$new/code:$new/code/frozen" "$py" -u "$new/code/paired.py" "$run" "$s" "$project" "$variant" > "$s.$variant.log" 2>&1
 done
done
"$py" -u "$new/code/test_pairs.py" "$run"
"$py" "$new/code/analysis.py" "$run"

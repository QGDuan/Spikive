#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/d311.sh"
export GSN6_TMP="$D311" GSN5_TMP="$D311/scratch"
mkdir -p "$D311"/{raw,ids,scratch}
if [[ ! -f $D311/keys.json ]];then "$py" -B code/p11prep.py;fi
for tag in "$@";do
  for sc in scan97 scan24 room garden horse truck lounge bonsai;do
    if [[ $tag != V10 && ! -f $D311/features/${sc}_${tag}.bin ]];then echo Missing "$sc" "$tag";exit 1;fi
  done
done
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai | xargs -P3 -I@ node code/d311bench.cjs @ "$@"
"$py" -B code/d311score.py "$@"

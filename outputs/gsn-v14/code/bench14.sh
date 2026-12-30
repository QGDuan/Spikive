#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
if [ ! -s "$P11_TMP/keys.json" ];then "$py" -B code/prep12.py;fi
printf '%s\n' ${SCENES12:-scan97 scan24 room garden horse truck lounge bonsai}| xargs -P"${JOBS12:-7}" -I@ node code/bench12.cjs @ "$@"
shift
if [ -n "$NOSCORE12" ];then exit 0;fi
"$py" -Bu code/"${EVAL12:-rgb12}".py "$@"
if [[ "$RETAIN" = 1 ]];then for tag in "$@";do cp "$P11_TMP"/ids/*_"$tag".npz metrics/p11_ids;done;fi

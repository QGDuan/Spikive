#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
export V=13 PORT=${PORT:-8793} WEB=W13 NATIVE=U13 S="$R12/ui" TMPDIR="$R12/test"
mkdir -p "$TMPDIR" "$S"
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock13.sha256)"
for job in "${@:-smoke}"; do
    node code/browser13.cjs "$job" >logs/"browser_$job.log" 2>&1 || { tail -15 logs/"browser_$job.log"; exit 1; }
    if [ "$job" = web ];then /usr/bin/python3 -B code/qa12_evidence.py --web W13 >logs/evidence13.log 2>&1;fi
    echo "OK $job"
done

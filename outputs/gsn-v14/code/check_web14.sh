#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
export V=14 PORT=${PORT:-8793} WEB=W14 NATIVE=U14 S="$R12/ui" TMPDIR="$R12/test"
mkdir -p "$TMPDIR" "$S"
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock14.sha256)"
for job in "${@:-smoke}"; do
    node code/browser14.cjs "$job" >logs/"browser_$job.log" 2>&1 || { tail -15 logs/"browser_$job.log"; exit 1; }
    if [ "$job" = web ];then /usr/bin/python3 -B code/qa12_evidence.py --web W14 >logs/evidence14.log 2>&1;fi
    echo "OK $job"
done

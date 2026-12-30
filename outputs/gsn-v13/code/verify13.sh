#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/env12.sh"
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock13.sha256)"
bash code/run12.sh deployed12 W13 U13 >logs/release13.log 2>&1
python3 - <<'PY'
import csv,json
from pathlib import Path
m=json.load(open('ray/data10/manifest.json'))
tag='W12'+m['scan97-radio-syn']['method'][:-1]
def rows(tag):
 return [(r['teacher'],r['scene'],r['idx'],r['direction'],r['click'],r['src'],r['view'],r['x'],r['y'],r['picked'],r['sha256'],r['iou'])for r in csv.DictReader(open('metrics/p11_'+tag+'_views.csv',encoding='utf-8-sig'))]
if Path(f'metrics/p11_{tag}_views.csv').exists():
 assert sorted(rows('W13'))==sorted(rows(tag))and len(rows(tag))==3044
 print('All 3044 final projections identical to dense',tag)
PY
echo "RELEASE REPLAY OK"
printf '%s\n' scan97 scan24 room garden horse truck lounge bonsai|xargs -P5 -I@ node code/isolate13.cjs @ >metrics/isolate13.jsonl &
isopid=$!
"$py" -Bu code/qa12_events.py U13 W13 >logs/events.log 2>&1
"$py" -Bu code/qa12.py --sem --pair U13 --pair W13 >logs/qafinal.log 2>&1
wait "$isopid"
test "$(wc -l <metrics/isolate13.jsonl)" -eq 32
echo "QA OK"

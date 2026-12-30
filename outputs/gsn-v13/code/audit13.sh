#!/bin/bash
# Read-only checks on the installed release and existing evidence.
set -eo pipefail
cd "$(dirname "$0")/.."
test "$(node code/fresh12_lock.cjs)" = "$(cat logs/lock13.sha256)"
(cd render && sha256sum --quiet -c metrics/checksums.sha256)
bash fresh/code/check13.sh
/usr/bin/python3 -B code/qa12_evidence.py --web W13
python3 - <<'PY'
import csv,json,hashlib
from pathlib import Path
M=Path('metrics')
read=lambda file:json.loads((M/file).read_text())
def rows(fn):return list(csv.DictReader((M/fn).open(encoding='utf-8-sig')))
for job,count in dict(web=272,native=240,frames=32,race=6,export=4,smoke=2).items():
 j=read('qa12_'+job+'.json')
 assert j['pass']and j['rev']==13 and j['tags']==['U13','W13']and not j['errors'] and len(j['records'])==count,job
 if job=='web':
    assert len(j['actions'])==32 and len(j['frames'])==32 and all(a['type']=='crossview'for a in j['actions'])
q=[json.loads(line) for line in (M/'isolate13.jsonl').read_text().splitlines()]
assert len(set((r['scene'],r['teacher']) for r in q))==32 and sum(x['n']for x in q)==1608
assert all(x['headZero']and x['orderAndWavesMatched']and not x['otherTeachers']and x['misbindingRejected']for x in q)
for tag in ['W12','U12','W13','U13','W13Same','W13NoSH','W13Fixed','W13Near','W12inhibitonly','W12facilonly']:
 assert len(rows('p11_'+tag+'_views.csv'))==3044,tag
c=rows('packed13.csv')
assert all(len({x[k] for x in c})==32 for k in ['cloud','feature','weight','code','asset'])
p=read('qa12_perf_release.json')
assert p['schemasAtStart']==p['schemasAtEnd'] and len(p['results'])==180 and not p['errors']and p['end']
for f,h in p['schemasAtStart'].items():assert hashlib.sha256((Path('ray')/f).read_bytes()).hexdigest()==h
print('PASS V13 browser, isolation, export, 32 independent records, revisions, ablations, paired speed tests')
PY

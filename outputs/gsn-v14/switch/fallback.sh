#!/usr/bin/env bash
set -euo pipefail
bash build.sh fallback
python3 wave.py "$R/fallback"
python3 visual14.py "$R/fallback"
# Simulate an uncached field, low-memory browser, and blocked optional workers.
# Test copies only. No changes to either released viewer.
python3 - <<'PY'
import os
from pathlib import Path
d=Path(os.environ['R'])/'fallback'
p=d/'decode12.js';s=p.read_text()
assert "const desktop=navigator.deviceMemory>=8;" in s
s=s.replace("const desktop=navigator.deviceMemory>=8;","const desktop=false;")
s=s.replace("const histogram14=!q.file","const histogram14=false&&!q.file")
p.write_text(s)
p=d/'time12draw.js';s=p.read_text()
assert 'const t=matteThread14||=new Worker(self.location.href);' in s
s=s.replace('const t=matteThread14||=new Worker(self.location.href);',"throw Error('Optional solver blocked by test');")
p.write_text(s)
PY
SCENES=scan97,garden KEEP=1 RAW=1 node bench.cjs fallback 18838 1 fallback
python3 - <<'PY'
from pathlib import Path
import json
read=lambda name:json.loads((Path('metrics')/(name+'.json')).read_text())
base=[x for x in read('rgb13') if x['scene']in('scan97','garden')and x['keep']]
trial=read('fallback')
assert len(base)==len(trial)==12
for a,b in zip(base,trial):
 for k in ['scene','teacher','hash']:assert a[k]==b[k],(k,a[k],b[k])
 assert not b['load']['hit']
print('Fallback RGB, projection, pulse, semantic and ID hashes matched for all 12 switches')
PY
# Test a secondary appearance worker which returns a structured error.
bash build.sh reject
sed -i "s/appearance14(q);return/throw Error('Synthetic worker failure')/" "$R/reject/decode12.js"
SCENES=scan97 KEEP=1 RAW=1 node bench.cjs reject 18838 1 reject
python3 - <<'PY'
import json
from pathlib import Path
read=lambda name:json.loads((Path('metrics')/(name+'.json')).read_text())
base=[q for q in read('rgb13') if q['scene']=='scan97' and q['keep']]
attempt=read('reject')
assert len(attempt)==len(base)==6 and all(x['hash']==y['hash'] for x,y in zip(base,attempt))
print('Owner-preserving appearance retry succeeded for 6 switches')
PY

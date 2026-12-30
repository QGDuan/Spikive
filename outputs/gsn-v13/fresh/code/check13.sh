#!/usr/bin/env bash
# Run offline, without opening the UI, modifying the data, or loading CUDA.
set -eo pipefail
source "$(dirname "$0")/env13.sh"
for f in planning ready_for_V13 supplemental final;do sha256sum -c --quiet logs/$f.sha256;done
for v in 12 13;do test "$(node code/lock13.cjs "$v")" = "$(cat logs/V$v.lock)";done
"$py" -B - <<'PY'
from fresh13_report import create,ROOT,OUT,paired,summary,targets,table,csvread
import json,hashlib,collections
create()
p=paired()
assert (OUT/'fresh13_pairs.csv').read_bytes()==table(p)
assert (OUT/'fresh13_summary.csv').read_bytes()==table(summary(p))
assert (OUT/'fresh13_targets.csv').read_bytes()==table(targets(p))
ctrl=csvread(OUT/'fresh13_controls.csv')
assert len(ctrl)==64 and all(r['same_pick']==r['same_ordered_ids']=='1'for r in ctrl)
assert len(csvread(OUT/'boundary_summary.csv'))==25
from statistics import mean
loo=csvread(OUT/'leave_one_target_out.csv')
assert len(loo)==215
for r in loo:
    include=[z for z in p if z['source']=='1'and z['size']!='dtu'and r['teacher'] in ('all',z['teacher'])
             and (z['scene'],z['idx'])!=(r['omitted_scene'],r['omitted_idx'])]
    assert len(include)==int(r['n_remaining'])
    assert abs(mean(z['delta']for z in include)-float(r['remaining_delta']))<1e-12
assert len(csvread(OUT/'boundary_subgroups.csv'))==80
for v in (12,13):
 tag='V'+str(v)
 a=csvread(OUT/f'boundary_{tag}.csv')
 assert len(a)==2260 and all(abs(float(r['boundary_iou'])-int(r['boundary_intersection'])/int(r['boundary_union']))<1e-12 for r in a)
 sceneassets=ROOT.parents[1]/('gsn-v'+str(v))/'ray'
 web=json.loads((OUT/f'fresh13_web_{tag}.json').read_text())
 for key,h in web['assets'].items():assert hashlib.sha256((sceneassets/key).read_bytes()).hexdigest()==h
 blobs=json.loads((sceneassets/'data10/manifest.json').read_text())
 for blob in blobs.values():
  b=b''.join((sceneassets/'data10'/f).read_bytes()for f in blob['parts'])
  assert hashlib.sha256(b).hexdigest()==blob['sha']
print('All fresh-ray checks passed.')
PY

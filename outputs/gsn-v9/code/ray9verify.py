"""Cross-check browser sessions, native seed archives and semantic labels. Read only the current static app."""
import csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
M=ROOT/'metrics';site=ROOT/'ray'
def table(k):
 with (M/(k+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def read(k):return json.loads((M/(k+'.json')).read_text())
scenes=set(json.loads((site/'cameras9.json').read_text()))
teachers={'sam1','sam2','dinov3','radio'}
ui,orbit=read('ray9browser'),read('ray9orbit')
assert ui['errors']==orbit['errors']==[]
expected={(s,t)for s in scenes for t in teachers|{'live'}}
assert len(ui['rows'])==len(expected)==40
raw=table('ray9rays')
for z in ui['rows']:
 sc,t=z['sc'],z['t'];expected.remove((sc,t))
 tag='I'if t!='live'else 'V'
 assert z['method']==('confirm'if tag=='I' else'observed')
 assert bool(z['classes'])==(t!='live')
 q,=[v for v in raw if v['method']==tag and v['index']=='0'and v['scene']==sc and v['teacher']==t]
 assert int(q['n'])==int(z['example'].replace(',','')) and z['example_seed'].endswith(q['seed']),(z,q)
assert not expected
assert len(orbit['stats'])==18 and len(orbit['test'])==8
assert all(not k for k in next(q for q in orbit['test']if q['sc']=='scan97')['local'].values())
labels=table('ray9bundle')
assert len(labels)==32
for r in labels:
 p=site/'labels'/(r['scene']+'-'+r['teacher']+'.bin')
 assert r['labels_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
assert sum(q['method']=='I' and q['seed_match']=='1'for q in raw)==1608
assert sum(q['method']in('U','V')and q['ordered_exact']=='1'for q in raw)==804
size=sum(p.stat().st_size for p in site.rglob('*')if p.is_file())
assert size<=2**28
print('40 combinations, example IDs and counts verified. 18 camera views, 8 orbit tests, 32 class maps, 1608 native teacher seeds and 804 legacy ordered outputs verified.',size,'bytes')

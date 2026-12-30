"""Compare four browser runs on fixed cameras with immutable previous outputs and current runtime."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
from pathlib import Path
import subprocess,os,shutil,sys,json,concurrent.futures,csv,hashlib,collections,time
base=Path(__file__).resolve().parent
old=base.parents[1]/'spikive-0'
stage=base.parents[1]/'gsn-v01-direct-release'/'ray'
scratch=Path((_sp_data + '/spikive-01-direct/work/ui'))
mode=sys.argv[1];assert mode in ['preview','live']
port={'preview':18702,'live':8793}[mode]
directory=base/mode
directory.mkdir(exist_ok=True)
scratch.mkdir(exist_ok=True,parents=True)
parts=int(os.environ.get('PARTS','3'));assert parts in range(1,5)
def load(path):return json.loads(path.read_text())
def save(path,d):path.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
def launch(k):
 tag='part'+str(k)
 env=dict(os.environ,DIR=mode+'/'+tag,SHARD=f'{k}/{parts}',TMPDIR=str(scratch),TEST_PORT=str(port))
 if 'ONLY' in env:del env['ONLY']
 log=directory/(tag+'.log')
 with log.open('w')as out:
  run=subprocess.run(['node',str(base/'qa.cjs'),'audit'],env=env,cwd=scratch,stdout=out,stderr=subprocess.STDOUT)
 if run.returncode:print(log.read_text()[-1800:],flush=True)
 return run.returncode
if 'verify' not in sys.argv:
 with concurrent.futures.ThreadPoolExecutor(max_workers=parts)as pool:
  codes=list(pool.map(launch,range(parts)))
 assert not any(codes),codes
finalWorker=hashlib.sha256((stage/'worker29.js').read_bytes()).hexdigest()
records=[]
for k in range(parts):
 bundle=load(directory/f'part{k}/audit.json')
 assert bundle['pass'] and not bundle['errors'] and not bundle['retired']
 assert bundle['base']==f'http://127.0.0.1:{port}/' and bundle['release']=='gsn-v01-direct-release'
 records+=bundle['tests']
with (old/'judge/rays.csv').open(encoding='utf-8-sig') as fp:
 rays={ (a['scene'],int(a['i'])):a for a in csv.DictReader(fp) if a['batch']=='main' and a['source']=='1' }
assert len(records)==116,len(records)
table=collections.defaultdict(list)
from urllib.parse import urlparse,parse_qs
warnings=[];order={'v0.0':0,'v0.1':1,'v0.0-wb':2,'v0.1-m':3}
read_manifest=lambda d:json.loads(d.read_text().splitlines()[0].split('=',1)[1].rstrip(';'))
manifest=read_manifest(stage/'joint01.js')
extra=read_manifest(stage/'boot33.js')
boot=read_manifest(stage/'boot12.js')
def href(q):return parse_qs(urlparse(q).query)
for row in records:
 sc,i,key=row['scene'],row['i'],row['key']
 direct=key=='v0.1-m';arm='V0.1-M' if key=='v0.0-wb' else key.upper()
 source=(base.parent if direct else old)/'runtime'/f'{sc}.json'
 signatures=manifest[key][sc] if key!='v0.0' else (extra['w14'].get(sc) or boot['packs'][sc+'-sam2-syn'])
 assert row['weights']==signatures['sha']
 query=href(row['url']);ray=rays[sc,i]
 for field in ['scene','view','x','y']:assert query[field]==[ray[field]],(row,field)
 assert int(ray['seed'])==row['seed'] and query['decoder']==[key] and query['teacher']==['sam2']
 if source.exists():
  runtime=load(source)
  reference=next(q for q in runtime['rows'] if q['batch']=='main' and q['arm']==arm and q['i']==i)
  assert (reference['sha'],reference['member'],reference['selected'],reference['seed'])==(row['sha'],row['member'],row['n'],row['seed']),(sc,i,key)
  current=load(base.parent/'runtime'/f'{sc}.json')
  assert current['worker']==finalWorker
  now=next(q for q in current['rows'] if q['batch']=='main' and q['arm']==key.upper() and q['i']==i)
  assert (now['sha'],now['member'],now['selected'],now['seed'])==(row['sha'],row['member'],row['n'],row['seed']),(sc,i,key)
  row['confirmed']=True
 else:
  assert direct;warnings.append((sc,i,key))
 table[(sc,i)].append(row)
assert len(table)==29 and len({k[0] for k in table})==28
for k,group in table.items():
 assert {q['key']for q in group}==set(order) and len(group)==4
 assert len({q['weights']for q in group})==4
 for field in ['seed','geometry']:assert len({q[field]for q in group})==1
 assert len({q['feature']for q in group if q['key']!='v0.0'})==1
if mode=='live':
 same={(t['scene'],t['i'],t['key']):t for t in load(base/'preview/audit.json')['tests']}
 for a in records:
  b=same[a['scene'],a['i'],a['key']]
  for f in ['seed','weights','sha','member','n','geometry']:assert a[f]==b[f],(f,a,b)
records.sort(key=lambda e:(e['scene'],e['i'],order[e['key']]))
overview={'base':bundle['base'],'release':bundle['release'],'browser':bundle['version'],'scenes':28,'inputs':29,'versions':['V0.0','V0.1','V0.0-WB','V0.1M'],'workerSha':finalWorker,'orderedIDs':116-len(warnings),'membership':116-len(warnings),'missingRuntime':warnings,'sameCameraAndGeometry':29,'sameAsPreview':116 if mode=='live' else None,'retired':[],'pass':not warnings}
save(directory/'audit.json',dict(**overview,tests=records))
save(directory/'confirmed.json',overview)
print(overview)
assert not warnings,warnings

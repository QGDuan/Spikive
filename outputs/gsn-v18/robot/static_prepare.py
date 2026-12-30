"""Independent intervention. Retain the original runtime and timing pass byte-for-byte."""
from pathlib import Path
import hashlib,json,datetime
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def make(fn,text):
    f=here/fn
    if f.exists():assert f.read_text()==text,fn
    else:f.write_text(text)
def transform(file,repl):
    src=(here/file).read_text()
    for a,b in repl:
        assert src.count(a)==1,a
        src=src.replace(a,b)
    return src
setup=transform('index.cjs',[
   (' const runtime=tick();', ''' a.equal(cls.count,0);
 const prep=tick();net.finish();const staticMs=tick()-prep;
 a.equal(cls.count,0);
 const runtime=tick();'''),
   ('assemblyMs:runtime-start,geometryMs:end-runtime','assemblyMs:runtime-start,geometryMs:end-runtime,staticMs')])
make('static.cjs',setup)
bench=transform('bench.cjs',[
   ("require('./index.cjs')","require('./static.cjs')"),("read('protocol.json')","read('protocol_static.json')"),
   ("local('traces')","local('prepared')"),("save('traces/","save('prepared/"),("save('machine.json'","save('machine_static.json'")])
make('bench_static.cjs',bench)
base=json.loads((here/'protocol.json').read_bytes())
for name,h in base['sha'].items():assert sha(here/name)==h
dest=here/'protocol_static.json'
base['sha'].update({k:sha(here/k) for k in ['static.cjs','bench_static.cjs','static_prepare.py','protocol.json','machine.json']})
base['when']=json.loads(dest.read_bytes())['when']if dest.exists()else datetime.datetime.now().astimezone().isoformat(timespec='seconds')
base['intervention']='Post-baseline latency-only experiment. The only inference change is net.finish() before warmup, materialising all static SH edges without any query or forward. No result reuse. The original timing results remain primary.'
make(dest.name,json.dumps(base,ensure_ascii=False,indent=1)+'\n')

"""Resident 3D prompt decoder. No references, mask predictor, historical click cache or network socket."""
import os,sys,time,json,traceback
from pathlib import Path
from collections import OrderedDict
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'context/code'))
from engine import Field, load, np, SCENES, hd, read, sha
def tick():return time.perf_counter_ns()*1e-6
class Runtime:
 def __init__(self,capacity=4):
    self.scene=OrderedDict()
    self.capacity=capacity
    self.meta=read(P/'reach/extra/metrics/plan.json')
    for key,h in self.meta['sha'].items():
        if key.endswith(('.so','.py','.json')):
            if hd(P/'reach/extra'/key)!=h:raise RuntimeError('Model signature mismatch')
 def field(self,s,mode):
    if s not in SCENES:raise ValueError('未知场景')
    name=(s,mode)
    if name in self.scene:
        self.scene.move_to_end(name)
        return self.scene[name],0.
    t=tick()
    # Share only immutable bytes between decoders of this same SAM2 scene.
    rec=next((m.rec for (name_s,_),m in self.scene.items() if name_s==s),None)
    while len(self.scene)>=self.capacity:
        self.scene.popitem(last=False)[1].close()
    if rec is None:rec=load(s)
    f=Field(rec,'Context',P/'reach/models') if mode=='Reach' else Field(rec,mode)
    f.rec=rec; self.scene[name]=f
    return f,tick()-t
 def process(self,method,body):
    if not isinstance(body,dict)or type(body.get('scene'))!=str:raise ValueError('需要场景')
    body=body.copy();s=body['scene'];mode=body.pop('mode','Scale')
    if mode not in ('Scale','Context','Linear','Reach'):raise ValueError('未知版本')
    if method=='warm'and set(body)=={'scene'}:
        f,ms=self.field(s,mode)
        return dict(scene=s,n=f.n,load_ms=ms,mode=mode,model='SAM2 '+mode,release=28)
    if method!='click'or set(body)!={'scene','prompts'}:raise ValueError('未知请求')
    rows=body['prompts']
    if not isinstance(rows,list)or not 1<=len(rows)<=32:raise ValueError('需要 1 到 32 个三维点')
    pts=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)!={'id','label'}or type(row['id'])!=int or type(row['label'])!=int or row['label'] not in [0,1]:
            raise ValueError('提示点格式不正确')
        pts.append((row['id'],row['label']))
    pos=[z for z,l in pts if l]
    if not pos:raise ValueError('至少需要一个正点')
    f,load_ms=self.field(s,mode)
    if any(z<0 or z>=f.n for z,l in pts) or len(set(z for z,l in pts))!=len(pts):raise ValueError('点号越界或重复')
    t=tick()
    r=f.multi(pts)
    elapsed=tick()-t
    last=pos[-1];ids=r['ids']
    waves=[len(pos)]+(len(pos)+r['history'][:,0].cumsum()).tolist()
    if len(waves)>1 and waves[-1]==waves[-2]:waves.pop()
    syn=f.synapse(last)
    syn['extra_out']=int((f.mode[f.start[last]:f.start[last+1]]==0).sum())
    return dict(scene=s,mode=mode,model='SAM2 '+mode,release=28,n=f.n,ids=ids.tolist(),sha=sha(ids),ms=elapsed,
                load_ms=load_ms,waves=waves,propagate_ms=r['ms'],synapse=syn,scale=float(np.exp(f.field[last,3])),
                observed=bool(f.refs[2][last]),rho=f.memory,service_ms=tick()-t,
                **{k:r[k]for k in ['fired','same','cross','events','touched','block']})
 def close(self):
    for f in self.scene.values():f.close()
    self.scene.clear()
if __name__=='__main__':
    runtime=Runtime()
    for line in sys.stdin:
        try:
            msg=json.loads(line);out=runtime.process(msg['method'],msg['body'])
            reply=json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        except ValueError as e:reply=json.dumps(dict(error=str(e),status=400))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            reply=json.dumps(dict(error='模型加载或解码失败，请重试',status=500))
        print(reply,flush=True)
    runtime.close()

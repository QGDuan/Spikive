"""New subject supplement after four locked evaluations. Use image coordinates for prompt, never the mask."""
from pathlib import Path
import json,hashlib
T=Path(__file__).resolve().parents[1];D=T/'subjects'
read=lambda p:json.loads(p.read_bytes())
pts=read(T/'newobjects/objects.json')['ok']
cs=read(T/'judge/cameras.json')
def ray(s,a):
 c=next(x for x in cs[s] if x['view']==a['src'])
 v=c['view'];w,h=c['size']
 assert not c['trained']
 return dict(seed=a['seed'],source=v,view=v,src=v,x=a['x'],y=a['y'],w=w,h=h,**{k:c[k]for k in ('size','K','R','T')})
plans={'rays':{s:[ray(s,z)for z in rr]for s,rr in pts.items()}}
for name,key in [('seeds','seed'),('new-seeds','new_seed')]:
 plans[name]={s:[z[key] for z in rr]for s,rr in pts.items()}
for k,v in plans.items():
 p=D/(k+'.json')
 if p.exists():assert read(p)==v
 else:p.write_text(json.dumps(v,ensure_ascii=False,indent=1))
print(plans['seeds'],plans['new-seeds'])

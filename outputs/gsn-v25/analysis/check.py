from pathlib import Path
import csv,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from paths import *
from lock import verify
import pandas as pd
cfg=verify();rows=[];links=[];arm=cfg['arms'];pairs=[];fields=[];mods=R/'metrics/events';seal={}
for s,t in TAGS:
 tag=f'{s}_{t}';old=np.load(R/f'metrics/stranded/{tag}.npy');seed=None
 meta=read(M/f'own/{tag}.json')
 assert meta['observed']==meta['assigned']
 for a in arm:
  key=f'{tag}_{a}';p=R/f'predictions/{key}.npz';j=mods/f'{key}.json'
  m=read(j);assert m['prediction_sha']==sha(p.read_bytes())
  seal[str(p.relative_to(R))]=m['prediction_sha'];seal[str(j.relative_to(R))]=sha(j.read_bytes())
  rec=dict(scene=s,teacher=t,arm=a,**{k:m[k]for k in ('n','xyz','feature','code','W','graph','cap','prep_ms','capacity_ms')})
  w=m['w'];rec.update(b=w[0],beta=w[1],gamma=w[2],gain=w[3],rho=w[4],zero_ceil=w[0]-.5*w[1]+w[2]+w[3])
  if a=='F25':
   assert meta['feature']==rec['feature'] and meta['codes']==rec['code'] and meta['F25']==rec['W'] and meta['adj']==rec['graph']
   assert rec['zero_ceil']<1e-9
  fields.append(rec)
  with np.load(p)as q:
   if seed is None:seed=q['seeds']
   assert np.array_equal(seed,q['seeds'])
   assert len(seed)==len(m['out'])
   offsets=q['offsets'];ids=q['ids']
   t0=np.unpackbits(q['touched_bits'],axis=1,count=m['n']).view('?')
   f0=np.unpackbits(q['fired_bits'],axis=1,count=m['n']).view('?')
   assert not np.any(f0&~t0)
   union=np.zeros(m['n'],bool)
   for i,r in enumerate(m['out']):
    sel=ids[offsets[i]:offsets[i+1]];ev=r['ev']
    assert seed[i]==r['seed'] and r['ids']==sha(sel) and len(sel)==len(np.unique(sel))
    assert (f0[i].sum()==r['active']==1+ev['same']+ev['cross']==len(sel)-ev['terminal'])
    assert (t0[i].sum()==ev['touched']+1) and t0[i,sel].all()
    assert r['block']+r['extra']+r['wait']+r['active']==t0[i].sum()
    assert ev['stop']+ev['terminalStop']==r['block']+(r['extra'] if a=='F25' else 0)
    assert f0[i,sel[:r['active']]].all()
    x=np.zeros(m['n'],bool);x[sel]=1;union|=x
    rows.append(dict(scene=s,teacher=t,arm=a,q=i,seed=r['seed'],h=sha(sel),ms=r['ms'],query=r['query'],relay=r['propagation'],
     touched=ev['touched'],raw_in=ev['events'],old_hard=r['block'],finite_extra=r['extra'],plausible_wait=r['wait'],B_nonneg=r['neutral'],same=ev['same'],cross=ev['cross'],core=r['active'],terminal=ev['terminal'],selected=len(sel),u_hit=t0[i,old].sum(),u_fire=f0[i,old].sum(),u_sel=x[old].sum()))
   links.append(dict(scene=s,teacher=t,arm=a,total=len(old),touched=t0[:,old].any(0).sum(),fired=f0[:,old].any(0).sum(),selected=union[old].sum()))
fields=pd.DataFrame(fields);df=pd.DataFrame(rows);lost=pd.DataFrame(links)
for k,x in [('fields',fields),('telemetry',df),('address_hits',lost)]:x.to_csv(R/f'metrics/{k}.csv',index=False,encoding='utf-8-sig')
for s,y in fields[fields.arm=='F25'].groupby('scene'):
 assert all(y[k].nunique()==4 for k in ['feature','code','W','graph'])
for x in arm:
 a=df[df.arm==x];b=lost[lost.arm==x];assert len(a)==264
 n=a.touched.sum()
 d=dict(arm=x,clicks=len(a),median=a.ms.median(),p95=a.ms.quantile(.95),over100=(a.ms>100).sum(),max=a.ms.max(),query_med=a['query'].median(),relay_med=a.relay.median(),single=(a.selected==1).sum(),
        candidates=n,ceiling=a.old_hard.sum(),finite_extra=a.finite_extra.sum(),still_wait=a.plausible_wait.sum(),B_nonneg=a.B_nonneg.sum(),same=a.same.sum(),cross=a.cross.sum(),terminal=a.terminal.sum(),
        lost_seen=b.touched.sum(),lost_fire=b.fired.sum(),lost_sel=b.selected.sum(),q_hit=(a.u_hit>0).sum(),q_fire=(a.u_fire>0).sum())
 print(*[d[k]for k in ('arm','lost_seen','lost_fire','lost_sel','q_hit','q_fire','ceiling','finite_extra','cross')])
 pairs.append(d)
pd.DataFrame(pairs).to_csv(R/'metrics/telemetry_summary.csv',index=False)
write(R/'metrics/predictions.json',dict(plan=sha((R/'metrics/plan.json').read_bytes()),sha=seal))

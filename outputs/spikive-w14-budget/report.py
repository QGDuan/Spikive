"""One source point, freeze 3D membership, weight views within clicks and clicks within reconstructions."""
from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
C=Path(__file__).resolve().parent
D=C/'play'
O=C.parent
def hd(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return pd.read_csv(p,keep_default_na=False)
def table(p,x):x.to_csv(C/p,index=False,float_format='%.10g',encoding='utf-8-sig')
def save(p,x):p.write_text(json.dumps(x,indent=1,ensure_ascii=False)+'\n')
release=O/'gsn-v02-budget-release/release.json'
bank=read(C/'catalog.json')
verify=read(D/'checked.json')
assert hd(D/'views.csv')==verify['score'] and hd(D/'decodes.csv')==verify['decodes']
reg=read(release);versions=reg['decoders']
assert verify['signature']==[reg['sha'][f] for f in ('worker29.js','multi29.js','budget14.js')]
points=['scene','batch','i','seed'];cond=['basis','budget','mode']
v=rows(D/'views.csv');d=rows(D/'decodes.csv').rename(columns={'version':'mode','round':'budget'})
v['budget']=v.budget.astype(str);d['budget']=d.budget.astype(str)
assert len(v)==1246*8 and len(d)==465*8
assert v.groupby(points+['view']).size().eq(8).all() and not v.duplicated(points+cond+['view']).any()
assert not d.duplicated(points+cond).any() and (d['core']+d.terminal==d['count']).all()
assert d.groupby(points+['budget']).steps.nunique().eq(1).all()
assert v.groupby(points+cond).source.sum().eq(1).all()
metrics=['iou','precision','recall']
meta=['size','physical','name']
raw=v[v.source==0].groupby(points+cond+meta)[metrics].mean().reset_index()
p=raw.merge(v[v.source==1][points+cond+['pixel','iou']].rename(columns={'iou':'source_iou'}),on=points+cond,validate='1:1')
p=p.merge(d,on=points+cond,validate='1:1')
args=pd.DataFrame([{k:z[k] for k in points+['view','x','y']} for z in read(C/'input/rays.json')])
p=p.merge(args,on=points,validate='m:1')
assert len(p)==465*8 and p.physical.nunique()==19
p[metrics+['source_iou']]*=100
p['url']='http://127.0.0.1:8793/?scene='+p.scene+'&teacher=sam2&decoder='+p['mode']+'&basis='+p.basis+'&view='+p.view.astype(str)+'&x='+p.x.astype(str)+'&y='+p.y.astype(str)+'&weightsSha='+p.model
table('clicks.csv',p)
cost=metrics+['source_iou','core','terminal','waves','stop','wait','count']
sums=[];comparisons=[]
contrasts=[(v,u) for i,v in enumerate(versions) for u in versions[:i]]
def contrast(tag,g,a,b,kind,left,right,metric='iou'):
    z=(a-b).sort_index()
    i,n=pd.factorize(z.index.get_level_values('physical'))
    N=len(n)
    lo,hi=None,None
    if N>1:
        if tuple(i) not in draws:
            weights=np.random.default_rng(310407).multinomial(N,np.full(N,1/N),size=10000)[:,i]
            draws[tuple(i)]=weights/weights.sum(1,keepdims=True)
        lo,hi=np.percentile(draws[tuple(i)]@z.values,[2.5,97.5])
    comparisons.append(dict(subset=tag,condition=g,kind=kind,first=left,second=right,metric=metric,sources=N,scenes=len(z),difference=z.mean(),ci025=lo,ci975=hi,up=int((z>1e-8).sum()),down=int((z< -1e-8).sum())))
draws={}
for tag,q in [('all',p),('original',p[~p.scene.str.startswith('d_')]),('extra',p[p.scene.str.startswith('d_')]),('small',p[p['size']=='small']),('large',p[p['size']=='large']),('medium',p[p['size']=='medium']),('lid',p[p.name.str.contains('红盖小罐盖')]),('body',p[p.name.str.contains('红盖小罐身')])]:
    sc=q.groupby(cond+['scene','physical'])[cost].mean()
    if tag=='all':table('scenes.csv',sc.reset_index())
    mean=sc.groupby(level=cond).mean()
    mean['subset']=tag;mean['scenes']=q.scene.nunique();mean['points']=q.shape[0]//8
    mean['hits']=q.groupby(cond).pixel.sum()
    sums.append(mean.reset_index())
    for basis in ['w14','clean']:
        z=sc.loc[basis]
        for a,b in contrasts:contrast(tag,basis+'/matched',z.loc['matched',a].iou,z.loc['matched',b].iou,'algorithm',a,b)
    for mode in versions:contrast(tag,mode,sc.loc['w14','matched',mode].iou,sc.loc['clean','matched',mode].iou,'graph','w14','clean')
summary=pd.concat(sums)
table('summary.csv',summary);table('effects.csv',pd.DataFrame(comparisons))
print(summary[summary.subset=='all'].pivot(index='mode',columns=['basis','budget'],values='iou').round(4).to_string())
print(summary[(summary.basis=='w14')&(summary.budget=='matched')].pivot(index='mode',columns='subset',values='iou').round(2).to_string())
receipts=[]
for s,pack in bank.items():
    a=read(C/f'refs/{s}.json')
    assert a['clockError']==a['terminalError']==0
    for r,vs in pack['rounds'].items():
        for m,b in vs.items():
            src=C/f'fit/{r}/{s}/{m}.json'
            assert reg['training'][f'{s}/{r}/{m}']==hd(src)
            f=read(src)
            assert f['rows']==a['trainSha'] and f['end']==a['calls']['sphere']['x']
            assert (np.abs(f['weights'][5:8]).sum()>0)==f['flags']['joint']
            assert f['steps']==(a['calls']['receiver']['accepted'])
            receipts.append(dict(scene=s,budget=r,mode=m,steps=f['steps'],solver=f['solver'],terminal=f['terminalSteps'],train=a['train'],valid=a['valid'],evaluations=f.get('evaluations'),stream=f.get('stream'),data=a['trainSha'],init=f['initial'][:5],W_delta=float(np.linalg.norm(f['weights'][5:8])),clock_error=a['clockError'],terminal_error=a['terminalError']))
counts=pd.DataFrame(receipts)
assert counts.groupby(['scene','budget']).steps.nunique().eq(1).all()
assert set(counts.budget)=={'matched'}
table('training.csv',counts)
if (C/'timing.json').is_file():
    z=pd.DataFrame(read(C/'timing.json'))
    assert len(z)==465*len(versions)
    ms=z.groupby('version')[['ms','cpu','anchor','propagate']].quantile([.5,.95]).unstack().reset_index()
    ms.columns=['mode','median_ms','p95_ms','cpu_median','cpu_p95','anchor_median','anchor_p95','propagate_median','propagate_p95']
    table('latency.csv',ms);print(ms[['mode','median_ms','p95_ms']].round(3))
save(C/'regression.json',dict(manifest=hd(release),scenes=28,versions=versions,fits=len(counts),activeGraphs=2,actualDecodes=len(d),sameOrderedV00=465,identicalV00Masks=verify['matchedPixels'],verifiedProjectionRows=len(v),summary=hd(C/'summary.csv'),**{'pass':True}))

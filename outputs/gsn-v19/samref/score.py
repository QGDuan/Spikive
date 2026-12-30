"""Recomputable full-resolution same-pixel SAM 2.1 mask reference, no oracle selection."""
import numpy as np,pandas as pd,hashlib,csv,json,shutil,gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
N=D.parent
G=D/'fields'
teachers=['sam1','sam2','dinov3','radio']
tags=['U14',*json.loads((N/'metrics/lock.json').read_bytes())['methods']]
read=lambda p:pd.read_csv(p,encoding='utf-8-sig')
def save(tab,name):
    tab.to_csv(D/name,index=False,encoding='utf-8-sig',float_format='%.10g',compression={'method':'gzip','mtime':0}if name.endswith('.gz')else None)
def sha(a):return hashlib.sha256(a).hexdigest()
def bits(a):return int(np.unpackbits(a).sum(dtype=np.int64))
def diff(a,b):
    tp=bits(a&b);union=bits(a|b)
    return tp/union if union else 0.
def score():
    frame=read(D/'reference.csv').merge(read(N/'eval/query19.csv'),on=['scene','q','x','y'],validate='one_to_one')
    assert len(frame)==300 and (frame.view==frame.src).all()
    refs={}; old={}
    for s,a in frame.groupby('scene'):
        with np.load(D/(s+'.npz'))as f:
            for r in a.itertuples():
                arr=f[str(r.q)];assert r.k==np.argmax([r.quality_0,r.quality_1,r.quality_2])
                m=arr[r.k];assert sha(m)==r.sha and bits(m)==r.area
                assert r.hit==bool(np.unpackbits(m)[r.y*r.W+r.x])
                refs[(s,r.q)]=m
                with np.load(N.parents[1]/f'work/interactive/rbf/evaluation/{s}_{r.idx}_{r.view}.npz')as z:
                    b=z['gt'].astype(bool);assert b.shape==(r.H,r.W)
                    old[s,r.q]=np.packbits(b)
    frame['prior_agreement']=[diff(refs[key],old[key])for key in zip(frame.scene,frame.q)]
    save(frame,'reference_vs_previous.csv')
    G.mkdir(exist_ok=True)
    recipes=[]
    for s,a in frame.groupby('scene'):
        for t in teachers:
            for tag in tags:recipes.append((s,t,tag,list(a.itertuples())))
    def one(rec):
        s,t,tag,queries=rec;name=f'{s}_{t}_{tag}'
        src=G/(name+'.npz')
        if not src.exists():shutil.copyfile(Path('/dev/shm/gsn19/gsref')/src.name,src)
        with gzip.open(N/f'eval/blind/views/{name}.csv.gz','rt',encoding='utf-8-sig')as f:
            runs={int(r['q']):r for r in csv.DictReader(f)if r['source']=='True'}
        rows=[]
        with np.load(src)as h:
            assert len(h.files)==len(queries)==len(runs)
            for r in queries:
                pred=h[f'{r.q}_{r.view}']
                ref=refs[s,r.q];prev=runs[r.q]
                assert tuple(int(prev[k])for k in ('x','y','view'))==(r.x,r.y,r.view)
                a=bits(pred);b=r.area;tp=bits(pred&ref);u=a+b-tp
                oldiou=diff(pred,old[s,r.q])
                assert a==int(prev['px']) and abs(oldiou-float(prev['iou']))<1.e-9
                rows.append(dict(scene=s,idx=r.idx,name=r.name,size=r.size,view=r.view,x=r.x,y=r.y,q=r.q,
                    teacher=t,method=tag,gt_px=b,pred_px=a,intersection=tp,union=u,fp=a-tp,fn=b-tp,
                    iou=tp/max(u,1),recall=tp/max(b,1),precision=tp/max(a,1),hit=r.hit,old_iou=oldiou,
                    seed=prev['seed'],ids=prev['id_sha'],mask_sha=sha(pred),ref_sha=r.sha))
        return rows
    with ThreadPoolExecutor(3)as pool:
        rows=pd.DataFrame([a for b in pool.map(one,recipes)for a in b])
    assert len(rows)==22800
    save(rows,'clicks.csv.gz')
    return rows
def analyze(rows):
    groups={'all60':rows,'regular43':rows[rows['size']!='dtu'],'large17':rows[rows['size']=='large'],
             'small26':rows[rows['size']=='small'],'dtu17':rows[rows['size']=='dtu'],'contains_click':rows[rows.hit==1],
             'without_sam2':rows[rows.teacher!='sam2'],'without_bonsai':rows[rows.scene!='bonsai']}
    per=[];paired=[]
    cols=['iou','recall','precision','old_iou']
    targets=rows.groupby(['scene','idx','name','size','teacher','method'])[cols].mean().reset_index()
    save(targets,'objects.csv')
    save(targets.groupby(['scene','method'])[cols].mean().reset_index(),'scenes.csv')
    for label,sub in groups.items():
        for t in ['all',*teachers]:
            a=sub if t=='all' else sub[sub.teacher==t]
            if not len(a):continue
            obj=a.groupby(['scene','idx','method'])[cols].mean().reset_index()
            scores=obj.pivot(index=['scene','idx'],columns='method',values='iou')
            assert not scores.isna().any().any()
            rng=np.random.default_rng(4219)
            ix=rng.integers(0,len(scores),size=(10000,len(scores)))
            scene=scores.index.get_level_values(0)
            env=np.array(['room'if s=='lounge'else s for s in scene])
            names,idx=np.unique(env,return_inverse=True);k=len(names)
            et=np.eye(k)[idx]
            gen=rng.integers(0,k,size=(10000,k))
            weights=np.eye(k)[gen].sum(1)@et.T
            weights/=weights.sum(1,keepdims=True)
            for tag,curve in obj.groupby('method'):
                pairs=a[a.method==tag]
                per.append(dict(group=label,teacher=t,method=tag,targets=len(curve),clicks=len(pairs),
                       **curve[cols].mean().to_dict(),micro=pairs.intersection.sum()/max(1,pairs.union.sum())))
            for low,high in [('U18','U19'),('U14','U19'),('U16','U19'),('U17','U19'),
                ('NoMod19','U19'),('Input19','U19'),('Neutral19','U19'),('Hard19','U19'),('Shared19','U19'),
                ('Bare19','Cell19'),('Flat19','U19'),('Route19','U19'),('Gain19','U19'),('Sync19','W19'),('Sync19','B19'),('Sync19','U19'),('interaction','U19')]:
                d=(scores[high]-scores[low]if low!='interaction'else scores.U19-scores.W19-scores.B19+scores.Sync19).to_numpy()
                ci=np.quantile(d[ix].mean(1),[.025,.975]);ec=np.quantile(weights@d,[.025,.975])
                paired.append(dict(group=label,teacher=t,base=low,trial=high,mean=d.mean(),
                            lo=ci[0],hi=ci[1],env_lo=ec[0],env_hi=ec[1],wins=int((d>0).sum()),losses=int((d<0).sum())))
    tab=pd.DataFrame(per);save(tab,'miou.csv')
    tbl=pd.DataFrame(paired);save(tbl,'paired.csv')
    print(tab[(tab.group=='all60')&(tab.teacher=='all')].to_string(index=False))
    print(tbl[(tbl.base=='U18')&(tbl.teacher=='all')].to_string(index=False))
if __name__=='__main__':analyze(score())


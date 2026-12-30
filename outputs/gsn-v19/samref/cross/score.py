from pathlib import Path
import csv,gzip,json,numpy as np, pandas as pd,shutil,hashlib
D=Path(__file__).resolve().parent;N=D.parents[1];F=D/'fields'
def read(f):return pd.read_csv(f,encoding='utf-8-sig')
def sha(b):return hashlib.sha256(b).hexdigest()
def records():
    F.mkdir(exist_ok=True)
    labels=json.loads((N/'eval/lock19.json').read_bytes())['geometry']
    base=read(D.parent/'clicks.csv.gz').set_index(['scene','teacher','method','q']).to_dict('index')
    tracks=read(D/'tracks.csv')
    pts={}
    for (s,v),rr in read(D/'reference.csv').groupby(['scene','view']):
        with np.load(D/f'{s}_{v}.npz')as b:
            for r in rr.itertuples():
                m=b[f'{r.tx}_{r.ty}'];assert sha(m)==r.sha
                pts[s,v,r.tx,r.ty]=(m,r)
    rows=[];lut=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1).astype('u1')
    files=pd.concat([read(D.parent/f'projection/alternate{i}.csv')for i in range(2)]).set_index(['scene','teacher','method'])
    for (s,t,g),a in tracks.groupby(['scene','teacher','geom']):
        for tag,key in labels.items():
            if g!=key:continue
            name=f'{s}_{t}_{tag}';f=F/(name+'.npz')
            if not f.exists():shutil.copyfile(Path('/dev/shm/gsn19/gsalt')/f.name,f)
            assert sha(f.read_bytes())==files.loc[(s,t,tag),'sha']
            with gzip.open(N/f'eval/blind/views/{name}.csv.gz','rt',encoding='utf-8-sig')as h:
                by={(int(x['q']),int(x['view'])):x for x in csv.DictReader(h)if x['source']=='False'}
            with np.load(f)as pack:
                for r in a.itertuples():
                    ref=base[s,t,tag,r.q]
                    old=by[r.q,r.view]
                    assert old['id_sha']==ref['ids'] and r.seed==ref['seed']
                    mask=pack[f'{r.q}_{r.view}']
                    n=int(lut[mask].sum());assert n==int(old['px'])
                    row=dict(scene=s,teacher=t,method=tag,geom=g,idx=ref['idx'],name=ref['name'],size=ref['size'],q=r.q,view=r.view,
                             seed=r.seed,ids=ref['ids'],tx=r.tx,ty=r.ty,inside=r.inside,matched=r.matched,strict=r.strict,
                             source_iou=ref['iou'],px=n,mask_sha=sha(mask))
                    if r.inside:
                        m,tr=pts[s,r.view,r.tx,r.ty]
                        tp=int(lut[mask&m].sum());den=n+tr.area-tp
                        iou=tp/max(den,1)
                        row.update(intersection=tp,union=den,ref_sha=tr.sha,ref_hit=tr.hit,iou=iou,
                                   absolute_gap=abs(iou-ref['iou']),worse_view=min(iou,ref['iou']))
                    rows.append(row)
    assert len(rows)==20140
    df=pd.DataFrame(rows)
    df.to_csv(D/'clicks.csv.gz',index=False,encoding='utf-8-sig',compression={'method':'gzip','mtime':0})
    return df
def analyze(df):
    summary=[];pairs=[]
    for key in ['inside','matched','strict']:
        for grp in ['all','large','small','dtu']:
            subset=df[df[key]==1]
            if grp!='all':subset=subset[subset['size']==grp]
            for t in ['all','sam1','sam2','dinov3','radio']:
                a=subset if t=='all'else subset[subset.teacher==t]
                if not len(a):continue
                # Cameras within a click, clicks within an object, then fields and objects.
                cols=['source_iou','iou','absolute_gap','worse_view']
                track=a.groupby(['scene','idx','teacher','q','method'])[cols].mean()
                obj=track.groupby(level=['scene','idx','teacher','method']).mean().groupby(level=['scene','idx','method']).mean()
                for tag,r in obj.groupby(level='method'):
                    summary.append(dict(filter=key,size=grp,teacher=t,method=tag,views=len(a[a.method==tag]),targets=len(r),**r.mean().to_dict()))
                vals=obj.iou.unstack('method')
                if 'U19'not in vals:continue
                for tag in ('U19','Neutral19'):
                    delta=(vals[tag]-vals.U18).dropna().to_numpy()
                    ci=np.quantile(np.random.default_rng(2019).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
                    pairs.append(dict(filter=key,size=grp,teacher=t,trial=tag,base='U18',delta=delta.mean(),lo=ci[0],hi=ci[1],objects=len(delta)))
    s=pd.DataFrame(summary);s.to_csv(D/'miou.csv',index=False,encoding='utf-8-sig')
    p=pd.DataFrame(pairs);p.to_csv(D/'paired.csv',index=False,encoding='utf-8-sig')
    print(s[(s.teacher=='all')&(s['size']=='all')&s.method.isin(['U18','U19','Neutral19'])].to_string(index=False))
    print(p[(p.teacher=='all')&(p['size']=='all')].to_string(index=False))
if __name__=='__main__':analyze(records())


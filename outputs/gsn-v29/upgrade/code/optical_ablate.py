"""All methods on the identical new rays. Independently replay the old seeds and verify pre-registered membership first."""
from pathlib import Path
import json,sys,numpy as np,hashlib,time,os
U=Path(__file__).resolve().parents[1];Z=U.parent;E=Z/'extended'
A=U/'ablate';A.mkdir(exist_ok=True)
sys.path.insert(0,str(E/'code'))
import predict as net
arms=['Trace','Context','Reach','Fixed','Static','Hold','Instant','Outbound']
def read(p):return json.loads(p.read_bytes())
def digest(x):return hashlib.sha256(x).hexdigest()
def decode(s):
    tag=s+'_sam2'
    rec=net.load(s)
    for k,r in [('extended',U),('frontier',U/'novel')]:
        src=r/f'matched/long/{tag}_Adaptive'
        if not src.with_suffix('.json').exists():
            assert not (Z/k/f'predictions/{tag}_Adaptive.npz').is_file()
            continue
        dst=A/k;dst.mkdir(exist_ok=True)
        cfg=read(src.with_suffix('.json'));n=cfg['n']
        with np.load(src.with_suffix('.npz'))as f:x=f['x'];y=f['y']
        for arm in arms:
            out=dst/(tag+'_'+arm)
            if out.with_suffix('.json').is_file():continue
            name=f'predictions/{tag}_{arm}.npz'
            path=Z/k/name
            assert digest(path.read_bytes())==read(Z/k/'metrics/predictions.json')['sha'][name]
            model=net.select(rec,arm)
            def pack(z):
                if z==-1:return net.pack(n,[])
                ids=model.click(int(z))['ids']
                return net.pack(n,ids)
            original=np.stack([pack(z)for z in y])
            with np.load(path)as locked:
                assert np.array_equal(y,locked['seeds'])and np.array_equal(original,locked['member_bits'])
            picked=np.stack([pack(z)for z in x]);model.close()
            np.savez_compressed(out.with_suffix('.npz'),original=original,picked=picked,x=x,y=y)
            a=dict(scene=s,n=n,method=arm,cloud=cfg['cloud'],membership=digest(original),repicked=digest(picked))
            out.with_suffix('.json').write_text(json.dumps(a,indent=1)+'\n')
        print('decoded',s,k,len(y),flush=True)
def run():
    os.environ['GSN_CHECKPOINT']='long'
    import compare,new_compare
    compare.configure()
    for s in read(E/'metrics/maps.json'):
        while not (U/f'matched/long/{s}_sam2_Adaptive.json').exists():time.sleep(4)
        decode(s)
        for k,c in [('extended',compare),('frontier',new_compare)]:
            dst=A/k
            for p in sorted(dst.glob(s+'_sam2_*.json')):c.score(p,p.with_suffix('.csv'))
def report():
    import pandas as pd
    frames=[];summary=[]
    for k,src,n in [('extended',U/'metrics',221),('frontier',U/'novel',38)]:
        chunks=list((A/k).glob('*.csv'))+list((src/'paired/long').glob('*.csv'))
        df=pd.concat([pd.read_csv(p)for p in chunks]);df['batch']=k
        assert len(df)==n*10*2 and not df.duplicated(['scene','method','q','view','mode']).any()
        assert (df.groupby(['scene','q','view']).agg({'after':'nunique','ref':'nunique'})==1).all().all()
        frames.append(df)
        for (a,b),part in df.groupby(['method','mode']):
            for scale,c in [('all',part),*part.groupby('scale')]:
                g=c.groupby(['scene','q'])
                stats=g[['old_iou','iou','old_recall','recall']].mean().groupby('scene').mean().mean().to_dict()
                summary.append(dict(batch=k,method=a,mode=b,scale=scale,scenes=c.scene.nunique(),points=g.ngroups,views=len(c),fp=int(c.fp.sum()),**stats))
    df=pd.DataFrame(summary)
    df.to_csv(U/'metrics/ablation8000.csv',index=False,encoding='utf-8-sig')
    pd.concat(frames).to_csv(U/'metrics/ablation8000_views.csv',index=False,encoding='utf-8-sig')
    print(df.query("scale=='all' and mode=='repick'").round(4).to_string(index=False))
if __name__=='__main__':
    if '--report'not in sys.argv:run()
    report()

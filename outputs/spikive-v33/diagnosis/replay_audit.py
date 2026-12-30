"""Locate and diagnose only the old exploratory Replay training-replay mismatch; no evaluation samples."""
from check33 import *
from train import traces,Triple,theta,forward,apertures,scene,A,H,contrast
import train
def investigate(s,cfg):
    initial=cfg['fit']['Replay']['initial'];log=cfg['fit']['Replay']['again']
    e=scene(s);assert e.lock==cfg['source']
    R=apertures(e)
    class Recorder(Triple):
        def run(self,seed,m,w,dst,d=None):
            arms,data=super().run(seed,m,w,dst,d)
            collected.append(dict(seed=seed,related=arms,group=self.sub))
            return arms,data
    a=Recorder(e,R,A);b=Recorder(e,R,H)
    collected=[]
    prev=train.prefix
    def capture(n,dst,out,chosen,early):
        z=prev(n,dst,out,chosen,early)
        rec=collected[-1]
        idx=next(i for i,d in enumerate(rec['related']) if d is out)
        rec['tier']=idx
        rec['pids']=chosen
        rec['ticks']=z[-1]
        rec['fired']=z[-2]
        if idx<2:
            parent=rec['related'][idx+1]
            parent_tick=np.full(n,np.iinfo(np.int32).max,'i4')
            parent_tick[parent['ids']]=parent['ticks']
            rec['permit']=parent_tick[chosen]
        else:rec['permit']=np.zeros_like(chosen)
        rec.pop('related')
        return z
    try:
        train.prefix=capture
        r,log2=traces(e,a,b,initial,pass_id=1)
    finally:train.prefix=prev
    assert log==log2
    rr=dict(r,surface=contrast(r['surface'],r['src_surface'],r['cross'],initial['law']))
    U=forward(gpu(np.array([initial[k]for k in theta])),rr)[0]
    U-=(r['tier']<2)*(initial['inhibit']*r['debt']+initial['adapt']*r['delay'])
    U-=(r['tier']==0)*(initial['fine_local']*r['debt']+initial['fine_adapt']*r['delay'])
    u=cpu(U)
    report=[]
    start=0
    for item in collected:
        k=len(item['pids'])
        selected=u[start:start+k]
        start+=k
        mismatch=(selected>=0)!=item['fired']
        for j in np.flatnonzero(mismatch):
            report.append(dict(scene=s,seed=item['seed'],group=item['group'],tier=int(item['tier']),address=int(item['pids'][j]),
                at=int(item['ticks'][j]),allowed_at=int(item['permit'][j]),actual=bool(item['fired'][j]),signed_u=float(selected[j])))
    assert len(report)==log2['mismatch']
    return report
@t.no_grad()
def main():
    rows=[];reports=[]
    for path in sorted((V/'triple/models').glob('*.json')):
        cfg=read(path)
        after=cfg['fit']['Replay']['again']; before=cfg['trace']
        assert [x['seed'] for x in after['starts']]==[x['seed']for x in before['starts']]
        for h in range(3):
            pieces=[a for a in after['starts']if a['tier']==h]
            rows.append(dict(scene=path.stem,tier=h,seeds=len(pieces),after_rows=sum(x['taken']for x in pieces),scene_mismatch=after['mismatch']))
        if after['mismatch']:reports.extend(investigate(path.stem,cfg))
    df=pd.DataFrame(rows)
    assert len(df)==84 and df.seeds.sum()==896
    df.to_csv(T/'replay-training.csv',index=False)
    (T/'replay-mismatch.json').write_text(json.dumps(reports,indent=2))
    print(df.groupby('tier')[['seeds','after_rows']].sum(),reports)
if __name__=='__main__':setup();main()

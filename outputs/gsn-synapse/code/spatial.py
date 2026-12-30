from common import *
from test_scene import setup_device
from test_dtu import mask,refs
from emit import Emitter,ROOT as OUT
from test_scene import timer
import time
def log(name):
    return list(csv.DictReader((OUT.parent/'gsn-lab/metrics'/name).open(encoding='utf-8-sig')))
@torch.no_grad()
def test(run):
    driver=setup_device()
    cases=[r for r in log('final.csv') if r['method']=='pulse' and r['direction']=='A']
    cases.extend(r for r in log('final_dtu.csv') if r['method']=='pulse' and r['view']=='23')
    rows=[]
    for sc in ['scan97','scan24','garden','truck','bonsai','room','horse','lounge']:
        path=run/'scenes'/sc
        R=Renderer(path)
        f=OUT/'models'/f'{sc}_sh.npz'
        for _ in range(180):
            if f.exists():break
            time.sleep(1)
        model=Emitter(sc,True);net=engine(path/'extended/ray_instant_snn.npz')
        old=[a for a in log('final_dtu.csv' if sc.startswith('scan') else 'final.csv') if a['method']=='global' and a.get('direction','A')=='A']
        model.query(0)

        if sc in PAIRS:targets=list(entries(path));other=second(path)
        if sc=='scan24':panes=json.loads((ROOT/'code/panes.json').read_text())['test']
        for z in cases:
            if z['scene']!=sc:continue
            i=int(z['idx']);s=int(z['seed']);j=int(z.get('click',0))
            A,B=PAIRS.get(sc,[23,43])
            if sc in PAIRS:
                info,gt,pts=targets[i]
                tpl=[(A,gt,None)]+([(B,other[i],None)] if i in other else [])
            else:
                tpl=[];info=dict(name='上罐' if sc=='scan97' else f'窗 {i+1:02}',size='dtu')
                for t in ([23,43,1,14] if sc=='scan97' else [23,43]):
                    shape=(R.v[t][2],R.v[t][1])
                    if sc=='scan97':
                        _,v,both=refs(t,shape);neg=both&~v
                    else:
                        v=mask(shape,panes[str(t)][i])
                        neg=np.logical_or.reduce([mask(shape,k) for h,k in enumerate(panes[str(t)]) if i!=h])
                    tpl.append((t,v,neg))
            sets={};L=net.click(s)[0] if s>=0 else np.empty(0,'i4')
            sets['pulse']=(L,0)
            for k in ['angle','L0','L1','L2']:
                active=model.query(s,k)
                sets[k]=(active,0)
                if k=='L2':
                    time_ms=np.median([timer(lambda:model.query(s,k))[1][0] for _ in range(7)]) if j==0 else 0.
                    sets[k]=(active,time_ms)
                    sets['union']=(np.union1d(L,active),0)
                    sets['intersect']=(np.intersect1d(L,active),0)
            for t,v,neg in tpl:
                for k,(ids,count) in sets.items():
                    h=R.mask(t,ids)
                    result=score(h,v)
                    if k=='pulse' and t==A:assert abs(float(z['iou'])-result['iou'])<1e-6
                    if k=='L2' and t==A and j==0:
                        entry=next(o for o in old if o['idx']==z['idx'] and o['seed']==z['seed'] and o.get('click','0')=='0' and int(o.get('view',A))==A)
                    rows.append(dict(scene=sc,idx=i,name=info['name'],size=info['size'],click=j,seed=s,view=t,source=t==A,method=k,ms=count,n=len(ids),bleed=int((h&neg).sum()) if neg is not None else '',**result))
        with (OUT/'metrics/spatial.csv').open('w',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f,list(rows[0]));wr.writeheader();wr.writerows(rows)
        print(sc,len(rows))
if __name__=='__main__':test(Path(sys.argv[1]))

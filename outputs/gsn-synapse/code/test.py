from common import *
from test_scene import setup_device
from test_dtu import mask,refs
from fire import Neurons,ROOT as OUT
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
        net=Neurons(sc,path/'extended/ray_instant_snn.npz')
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
            sets={}
            for kind in ('fan','top'):
                l,d,c=net.fire(s,method=kind)
                sets['pulse']=(l,0)
                for votes in (1,2,3):
                    sets[kind+str(votes)]=(np.flatnonzero(c>=votes).astype('i4'),len(d))
            assert sets['top1'][1]==sets['fan1'][1]
            for t,v,neg in tpl:
                for k,(ids,count) in sets.items():
                    h=R.mask(t,ids)
                    result=score(h,v)
                    if k=='pulse' and t==A:assert abs(float(z['iou'])-result['iou'])<1e-6
                    rows.append(dict(scene=sc,idx=i,name=info['name'],size=info['size'],click=j,seed=s,view=t,source=t==A,method=k,aims=count,n=len(ids),bleed=int((h&neg).sum()) if neg is not None else '',**result))
        with (OUT/'metrics/clicks.csv').open('w',encoding='utf-8-sig') as f:
            wr=csv.DictWriter(f,list(rows[0]));wr.writeheader();wr.writerows(rows)
        print(sc,len(rows))
if __name__=='__main__':test(Path(sys.argv[1]))

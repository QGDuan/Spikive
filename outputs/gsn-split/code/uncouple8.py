"""Uncoupled physical visibility control on the four final packaged teacher geometries.

source code/env8.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -uB code/uncouple8.py
python3 -B code/uncouple8.py --summary

Add --reliability to evaluate the learned conditional head after training reliability8.py.
No fitting. Mode 8 replaces only the last visibility multiplier in the gate.
The Anchor, proposal-conditioned stop head, graph and physical picks do not change.
"""
import gc,json,tempfile,time,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from delivery8_eval import (A,G,saved,rows_file,model,SCENES,TEACHERS,MET,DATA,eval6,require,
                            stat8,sha,TMP)


LEARNED='--reliability' in sys.argv
TAG='reliability8' if LEARNED else 'uncouple8'

def decode(sc,t,seeds,proof):
    import base8 as b
    import conditional8
    from anchor8 import Anchor
    z=b.open_scene(sc,t+'_refine')
    prior,stop=model(t)
    z.prompts=Anchor(z,prior,True)
    z.params['joint']=np.fromfile(stop/'stop.bin','<f4')
    checksum=dict(teacher=t+'_refine',scene=sc,width=32,semantics=z.frozen_sha,graph=b.j.digest(z.p.remote),
                  tokens=b.j.digest(z.p.buf),surface=b.j.digest(z.surface),window=b.j.digest(z.p.model[0]),
                  selector=A.digest(prior/'selector.bin'),stop=sha(z.params['joint']))
    require(checksum==proof,f'changed model {t}/{sc}')
    def calls(mode):
        # joint is mandatory. observed would override the explicit mode with 1.
        records=[]
        for seed in seeds:
            a=z.clicks([int(seed)],'joint',1,mode=mode)[0]
            require((seed==-1 and not len(a))or (len(a)and a[0]==seed),'seed mismatch')
            records.append(a)
        return records
    original=calls(1)
    if LEARNED:
        import reliability8
        reliability8.bind(z,t)
        fixed=calls(11)
        checksum['reliability']=sha(z.params['joint'][417:])
    else:
        conditional8.change(z)
        fixed=calls(8)
    require(b.j.digest(z.f.f)==z.frozen_sha and not z.f.f.flags.writeable,'changed frozen features')
    z.prompts=None
    return original,fixed


def one(sc,S,tmp,ray):
    from scipy.special import expit
    import torch
    qs=eval6.tasks(sc)
    meta=eval6._prepare(sc,tmp,qs)
    R=S.Renderer(tmp)
    import non_diff_mechanism
    require(str(S.RUN/'corrected')in non_diff_mechanism._C.__file__,'rasterizer')
    n=len(R.rgb);require(n==meta['n'],'vertex count')
    blob=saved(sc)
    orig={r['method']:r for r in blob['audit']if r['geometry']=='teacher'}
    op=expit(R.m._opacity.detach().cpu().numpy().ravel().astype(float))
    def prepare(t):
        data=G.load_geometry(sc,t,n)
        require(A.digest(G.SOURCE/t/f'{sc}.npz')==blob['source']['inputs'][t],f'changed final geometry {t}/{sc}')
        seeds=G.picks(ray,R.v,data,op,qs)
        require(orig[t]['seed_sha']==sha(seeds),'ray change')
        a,b=decode(sc,t,seeds,blob['proof'][t])
        Q=[dict(q,seed=int(s))for q,s in zip(qs,seeds)]
        return seeds,eval6.checked_predictions({'old':a,'new':b},Q,n)
    with ThreadPoolExecutor(max_workers=3)as pool:cases=dict(zip(TEACHERS,pool.map(prepare,TEACHERS)))
    # Read the previous selections and masks only after both arms are complete.
    with rows_file(sc)as f:
        import csv
        ref={(r['method'],A.key(r)):r for r in csv.DictReader(f)if r['geometry']=='teacher'and r['mode']=='repick'}
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
    rows=[];audit=[]
    with np.load(A.V6/f'render/consensus/{sc}.npz')as z:R.m._features_rest[:,:3].add_(torch.from_numpy(z['delta'].astype('f4')).cuda()[:,1:4])
    for t,(seeds,pred)in cases.items():
        G.install(R.m,G.load_geometry(sc,t,n))
        with np.load(DATA/f'fields/{t}/{sc}.npz')as z:R.m._semantic=torch.from_numpy(z['f']).cuda()
        require(sha(R.m._semantic.cpu().numpy())==orig[t]['feature'],'wrong teacher')
        checks={r['view']:r['alpha']for r in blob['views']if r['geometry']==t and r['click']}
        d=G.projections(R,labels,qs,pred,checks)
        R.cam.clear()
        nr=0
        for (name,i,v),out in d.items():
            if name!='new':continue
            q=qs[i];k=A.key(dict(q,view=v));r=ref[t,k]
            a=pred['old'][i];b=pred['new'][i]
            require(r['sha256']==sha(a)and int(r['used_seed'])==int(seeds[i])and int(r['n'])==len(a),'base ID drift')
            require(all(str(r[f])==str(x)for f,x in d['old',i,v].items()),'base metric drift')
            rows.append(dict(method=t,**q,view=v,picked=int(seeds[i]),n0=len(a),n1=len(b),equal=int(np.array_equal(a,b)),
                             sha256=sha(b),**{f+'0':r[f]for f in ('iou','precision','recall','fp','fn','bleed')},**out))
            nr+=1
        audit.append(dict(method=t,scene=sc,queries=len(seeds),projections=nr,
                          reliability=A.digest(model(t)[1]/'reliability.bin') if LEARNED else '',
                          same_ids=sum(np.array_equal(a,b)for a,b in zip(pred['old'],pred['new'])),
                          **{k:orig[t][k]for k in ('seed_sha','feature','selector','stop','graph')}))
    require(len(rows)==len(ref)==4*len(A.reference(sc)),'missing projection')
    print(sc,len(rows),'projections',flush=True)
    return rows,audit


def run():
    import torch
    import observations as ob
    import conditional8
    S=eval6._runtime()
    torch.cuda.set_per_process_memory_fraction(1500*2**20/torch.cuda.get_device_properties(0).total_memory)
    if LEARNED:
        import reliability8
        reliability8.core()
    else:conditional8.conditional(32)
    rows=[];audit=[]
    TMP.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=TMP)as d,torch.no_grad():
        ray=ob.build(G.Path(d))
        for sc in SCENES:
            with tempfile.TemporaryDirectory(dir=d)as sub:r,a=one(sc,S,G.Path(sub),ray)
            rows.extend(r);audit.extend(a)
            gc.collect();torch.cuda.empty_cache()
    require(len(rows)==3044 and sum(r['queries']for r in audit)==1608,'incomplete experiment')
    A.save_csv(MET/f'{TAG}_views.csv',rows)
    A.save_csv(MET/f'{TAG}_audit.csv',audit)
    print('peak reserved MiB',round(torch.cuda.max_memory_reserved()/2**20,1),flush=True)


if __name__=='__main__'and '--summary'not in sys.argv:run()


def report():
    ref={}
    for sc in SCENES:ref.update(A.reference(sc))
    groups=stat8.indexed(ref)
    baseline={(r['method'],r['group']):r for r in eval6.read_csv(MET/'delivery8_summary.csv')
              if r['mode']=='repick' and r['geometry']=='teacher'}
    raw=eval6.read_csv(MET/f'{TAG}_views.csv')
    table=[];stats=[]
    for t in TEACHERS:
        rows={A.key(r):r for r in raw if r['method']==t}
        require(rows.keys()==ref.keys(),'target set mismatch')
        x={f:np.array([float(rows[k][f]or 0)for k in ref])for f in
           ('iou','iou0','precision','precision0','recall','recall0','fp','fn','bleed','fp0','fn0','bleed0','n0','n1','equal')}
        for group,ix in groups.items():
            base=baseline[t,group]
            delta=x['iou'][ix]-x['iou0'][ix]
            d=dict(method=t,group=group,n=len(ix),iou0=x['iou0'][ix].mean(),iou=x['iou'][ix].mean(),
                   delta=delta.mean(),**stat8.paired_directions(delta),
                   precision0=x['precision0'][ix].mean(),precision=x['precision'][ix].mean(),
                   recall0=x['recall0'][ix].mean(),recall=x['recall'][ix].mean(),
                   fp0=int(x['fp0'][ix].sum()),fp=int(x['fp'][ix].sum()),fn0=int(x['fn0'][ix].sum()),fn=int(x['fn'][ix].sum()),
                   bleed0=int(x['bleed0'][ix].sum())if group.startswith('scan')else '',
                   bleed=int(x['bleed'][ix].sum())if group.startswith('scan')else '',
                   points0=x['n0'][ix].mean(),points=x['n1'][ix].mean(),
                   drop10=int((delta<=-.1+1e-12).sum()),gain10=int((delta>=.1-1e-12).sum()))
            require(int(base['n'])==len(ix)and all(abs(float(base[f])-d[f+'0'])<1e-10
                    for f in ('iou','precision','recall','fp','fn','points'))and str(d['bleed0'])==base['bleed'],
                    f'delivery8 summary drift {t}/{group}')
            table.append(d)
            if group in stat8.PROBES:
                _,result=stat8.clustered(delta,ix,list(ref),dict(method=t,group=group))
                if result:stats.append(result)
    A.save_csv(MET/f'{TAG}.csv',table);A.save_csv(MET/f'{TAG}_inference.csv',stats)
    for group in ('all','small','large','horse','garden','horse_large','garden_large','five','B','reverse','plate','handle','scan24','scan97'):
        print(group,*[f"{100*r['iou0']:.2f}->{100*r['iou']:.2f}"for r in table if r['group']==group])
    for r in table:
        if r['group']in ('all','scan24','scan97'):
            print(r['method'],r['group'],'bleed',r['bleed0'],r['bleed'],'P,R',
                  *[round(100*r[f],2)for f in ('precision0','precision','recall0','recall')])


if __name__=='__main__':report()

"""Supplementary evaluation only. Run via env5.sh. Development labels are
read only by this harness after calling the relative scale decoder.
"""
import csv,gc,hashlib,os,sys,time
from pathlib import Path
import numpy as np
from stage5 import OUT,SCENES,post,path_for,TMP
from scale_relative import ScaleRelative
from temporal import Temporal
from pulse5 import Pulse5
ROOT=OUT.parents[1]
WORK=ROOT/'work/interactive'
M=OUT/'metrics'
sys.path[:0]=[str(WORK/'corrected'),str(WORK/'corrected/libs')]
import torch
import score_rbf as S
from bench import fnv
from eval_extended import all_masks,pick

def init(arm,sc):
    if arm=='guided':
        path=next((WORK/f'adaptive/guided/{sc}/samples').glob('*'))
        d=Temporal(sc,path/'net')
        decoder=lambda s:d.click(s,'guarded')[0]
        ref,baseline=OUT.parent/f'gsn-adaptive/metrics/results_guided_{sc}.csv','guarded'
        mod=None
    else:
        path=path_for(arm,sc);d=Temporal(sc,path/'net',post(arm,sc));p=Pulse5(arm,sc,d)
        decoder=lambda s:p.click(s,'joint')[0]
        ref,baseline=M/f'eval_{arm}_{sc}.csv','joint'
        mod=p.model
    return path,d,decoder,mod,ref,baseline

@torch.no_grad()
def check(arm,sc):
    start=time.perf_counter()
    path,d,decoder,mod,ref,baseline=init(arm,sc)
    obj=ScaleRelative(sc,d,path,policy=mod)
    R=S.Renderer(path)
    import non_diff_mechanism
    assert str(WORK/'corrected') in non_diff_mechanism._C.__file__ and len(R.rgb)==d.n
    pix={};preds={}
    for z in [x for x in S.cases(False) if x['scene']==sc]:
        t=z['src']
        if t not in pix:pix[t]=pick(path,t)
        seed=int(pix[t][z['y'],z['x']])
        base=decoder(seed)
        t0=time.perf_counter_ns();out=obj.click(seed,base,direct=False)['relative']
        ms=(time.perf_counter_ns()-t0)/1.e6
        stats=obj.trace() if seed>=0 else {k:0 for k in 'route rank usable effective kish top_view top_support base_n candidate_n base_score candidate_score bits waves reads refused'.split()}
        if seed<0:
            stats['route']='miss';assert not len(out)
        else:
            assert out.dtype==np.int32 and out[0]==seed and out.min()>=0 and out.max()<d.n and len(np.unique(out))==len(out)
        preds[(z['direction'],z['idx'],z['click'])]=({**z,'seed':seed},base,out,stats,ms)
    refs={(r['direction'],int(r['idx']),int(r['click']),int(r['view'])):r for r in S.read(ref) if r['method']==baseline}
    labels=list(S.ground_truth(WORK/'scenes'/sc,R))
    records=[]
    snapshots=TMP/'relative_masks'/arm
    snapshots.mkdir(exist_ok=True,parents=True)
    for key,(z,base,out,stats,ms) in preds.items():
        name,size,env,maps=labels[z['idx']]
        for t,(gt,neg) in maps.items():
            alpha,imgs=all_masks(R,t,dict(base=(base,),relative=(out,)))
            src=refs[(*key,t)]
            b=imgs['base']>=.5;bg=S.score(b,gt)
            assert int(src['seed'])==z['seed'] and int(src['hash'])==fnv(base) and int(src['n'])==len(base)
            assert abs(float(src['iou'])-bg['iou'])<1.e-10
            y=imgs['relative']>=.5;metrics=S.score(y,gt);norm=S.score((alpha>.05)&(imgs['relative']>=.5*alpha),gt)
            if z['direction']=='A' and z['click']==0:
                target=snapshots/f"{sc}_{z['idx']}_{t}.npz"
                tmp=target.with_suffix('.partial.npz')
                np.savez_compressed(tmp,relative=y,relative_normal=(alpha>.05)&(imgs['relative']>=.5*alpha),gt=gt)
                with np.load(tmp) as test:
                    assert np.array_equal(test['relative'],y) and np.array_equal(test['gt'],gt)
                tmp.replace(target)
            records.append(dict(**z,arm=arm,name=name,size=size,env=env,view=t,source=t==z['src'],
                method='relative',baseline=baseline,base_iou=bg['iou'],base_norm_iou=src['norm_iou'],n=len(out),hash=fnv(out),**metrics,
                delta=metrics['iou']-bg['iou'],norm_iou=norm['iou'],gt_px=int(gt.sum()),coverage=float((alpha[gt]>=.5).mean()),
                bleed=int((y&neg).sum()) if neg is not None else '',extra_ms=ms,**stats))
    assert len(records)==len(refs)
    S.save(M/f'relative_{arm}_{sc}.csv',records)
    for mode in ('center','five','reproject'):
        subset=[x for x in records if x['direction']=='A' and (mode=='five' or x['click']==0)
                and (x['source']!=(mode=='reproject') or x['size']=='dtu')]
        if not subset:continue
        print(arm,sc,mode,len(subset),'changed',sum(x['route']=='conditional' for x in subset),
              'base→relative',*[round(100*np.mean([x[k]for x in subset]),2)for k in ['base_iou','iou','delta']],flush=True)
    print(arm,sc,'seconds',round(time.perf_counter()-start,2),'GPU peak MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':
    driver=S.setup_device()
    torch.cuda.set_per_process_memory_fraction(.095)
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        arm,sc=name.split('/')
        check(arm,sc)
        gc.collect();torch.cuda.empty_cache()

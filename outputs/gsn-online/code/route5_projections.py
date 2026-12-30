"""Fill missing V4 counterfactuals with the original renderer, using identical clicked IDs.
The selection model itself never consumes any target annotation, projected mask or click location.
"""
from pathlib import Path
import csv,gc,torch,numpy as np
from stage import RUN,source
import score_rbf as S
import relay_engine as re
from bench import fnv
A=Path(__file__).resolve().parents[2]/'gsn-adaptive/metrics'
M=A.parents[1]/'gsn-online/metrics'
@torch.no_grad()
def process(sc,arm):
    path=source(sc,arm)
    d=path/'net'
    re.OUT=re.LAB=d
    net=re.Relay(sc,opts=1)
    R=S.Renderer(path)
    assert len(R.rgb)==net.n
    labels=list(S.ground_truth(RUN/'scenes'/sc,R))
    rows=S.read(A/f'results_{arm}_{sc}.csv')
    key=lambda z:tuple(z[t] for t in ['direction','idx','click','src'])
    second={key(z):bool(int(z['second'])) for z in S.read(A/f'trace_{arm}_{sc}.csv') if z['method']=='same'}
    out=[]; n_render=n_check=0
    for z in rows:
        if z['method']!='same':continue
        t=int(z['view'])
        s=int(z['seed'])
        idx=int(z['idx'])
        ids,ends,reads=net.click(s) if s>=0 else (np.empty(0,'i4'),[],0)
        rec={k:z[k] for k in ['scene','direction','idx','click','src','view','source','seed','name','size','arm']}
        rec.update(n=len(ids),hash=fnv(ids),waves=len(ends),reads=reads,second=int(second[key(z)]))
        gt,neg=labels[idx][-1][t]
        # Re-use matched labelled renders only when the exact selection is guaranteed.
        if rec['second']:
            assert rec['hash']==int(z['hash']) and rec['n']==int(z['n'])
            if n_check<2:
                m=R.mask(t,ids);assert S.score(m,gt)['iou']==float(z['iou'])
            n_check+=1
            rec.update({k:z[k] for k in ['iou','precision','recall','px','fp','fn','bleed']})
        else:
            m=R.mask(t,ids);n_render+=1
            rec.update(**S.score(m,gt),bleed=int((m&neg).sum()) if neg is not None else '')
        out.append(rec)
    S.save(M/f'route5_forced_{arm}_{sc}.csv',out)
    print(sc,arm,n_check,n_render,torch.cuda.max_memory_reserved()/2**30,flush=True)
if __name__=='__main__':
    dev=S.setup_device()
    torch.cuda.set_per_process_memory_fraction(.11)
    for arm in ['guided','control']:
        for sc in S.SCENES:
            process(sc,arm)
            gc.collect();torch.cuda.empty_cache()

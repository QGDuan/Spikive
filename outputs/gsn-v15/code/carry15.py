"""Paired transport of exact U14 memberships across the common ancestry tree.
No picking, no GSN execution, no change of the parent decision, no mask enters projection.
"""
from pathlib import Path
import sys,time,os,hashlib,json,csv,gzip,gc
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'history'))
import score15 as s
from common15 import queries,expand,save,table,TMP
import numpy as np, torch
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
OUT=BASE/'carry';OUT.mkdir(exist_ok=True)
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read_base(sc,t):
    y=s.PULSE/f'{sc}_{t}_U14.npz';proof=json.loads((s.C/f'{sc}_{t}_U14.json').read_text())
    assert hashlib.sha256(y.read_bytes()).hexdigest()==proof['variants']['']['file']
    with np.load(y)as f:
        ids=f['ids'];off=f['offsets'];sd=f['seeds']
    assert sha(ids)==proof['variants']['']['ids']
    return [ids[i:j]for i,j in zip(off,off[1:])],sd
def file(sc,t,ver):return OUT/f'{sc}_{t}_{ver}.csv.gz'
@torch.no_grad()
def transport(sc,t,ver,workers,reseed=None):
    Q=queries(sc);base,seeds=read_base(sc,t)
    p=s.path15(sc,t,ver);model=s.from_ply(p,3);n=len(model._xyz)
    meta=json.loads(p.with_suffix('.json').read_text())
    assert meta['ply_sha']==hashlib.sha256(p.read_bytes()).hexdigest()
    old=json.loads(s.path15(sc,t,'U14').with_suffix('.json').read_text())
    n0=old['n'];assert meta['source']==old['ply_sha']
    parent=np.load(p.with_suffix('.parent.npy')) if ver=='U15'else np.arange(n,dtype='<i4')
    assert parent.shape==(n,) and np.array_equal(parent[:n0],np.arange(n0))
    if ver=='U15':assert sha(parent)==meta['parent_sha']
    repick=json.loads((TMP/f'in/{sc}_{t}_{ver}.json').read_text())['rows']
    assert len(Q)==len(seeds)==len(repick)
    if reseed:
        base=reseed(sc,t,base,seeds,parent,repick)
    rows=[];groups=defaultdict(dict)
    for q in expand(Q):
        qi=q['q'];r=repick[qi];oldseed=seeds[qi];ids=base[qi]
        assert (r['src'],r['x'],r['y'])==(q['src'],q['x'],q['y'])
        pix=r['seed'];pseed=int(parent[pix])if pix>=0 else -1
        key=(q['idx'],sha(ids))
        cell=groups[q['view']].setdefault(key,(ids,[]))
        cell[1].append(len(rows))
        rows.append(dict(**q,teacher=t,geometry=ver,parent_selection=key[1],seed14=oldseed,repick=pix,ancestor=pseed,
                  same_seed=int(pseed==oldseed and pseed>=0),ancestor_selected=int(pseed in ids),n_original=len(ids)))
    color=torch.zeros((n,3),device='cuda');bg=torch.zeros(3,device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    per=torch.as_tensor(parent[n0:],dtype=torch.long,device='cuda')
    for v,jobs in groups.items():
        camera=s.mkcam(None,(f'{v:04d}.png',*s.cam(sc,v)[1:]))
        batch=list(jobs.items());targets={};queue=[]
        for k in range(0,len(batch),3):
            piece=batch[k:k+3];color.zero_()
            for j,(_,(ids,_))in enumerate(piece):
                color[torch.as_tensor(ids,dtype=torch.long,device='cuda'),j]=1
            if n>n0:color[n0:]=color[:n0][per]
            frame=s.render(camera,model,pipe,bg,override_color=color)
            if k==0:coverage=(frame['rend_alpha'][0]>=.5).cpu().numpy()
            masks=(frame['render']>=.5).cpu().numpy()
            for j,((idx,_),(_,index))in enumerate(piece):
                if idx not in targets:targets[idx]=s.truths(sc,idx,v,coverage)
                for ii in index:
                    q=rows[ii]
                    q['retains_click']=int(masks[j,q['y'],q['x']])if q['source'] else ''
                queue.append((workers.submit(s.metrics,masks[j],targets[idx]),index))
                s.flush_finished(queue,rows)
            del frame
        s.flush_finished(queue,rows,True)
    save(file(sc,t,"ancestor" if reseed else ver),gzip.compress(table(rows),compresslevel=5,mtime=0))
    print(sc,t,ver,len(rows),flush=True)
def main():
    pending=[(sc,t,ver)for sc in ('scan97','scan24','room','bonsai','lounge','horse','garden','truck') for t in s.TEACHERS for ver in ('X15','U15')if not file(sc,t,ver).exists()]
    driver=s.setup_device()
    torch.cuda.set_per_process_memory_fraction(1450*2**20/torch.cuda.get_device_properties(0).total_memory)
    with ThreadPoolExecutor(2)as workers:
        while pending:
            for sc,t,ver in pending.copy():
                if not (TMP/f'in/{sc}_{t}_{ver}.json').exists():continue
                transport(sc,t,ver,workers);pending.remove((sc,t,ver));gc.collect();torch.cuda.empty_cache()
            if pending:time.sleep(4)
if __name__=='__main__':main()

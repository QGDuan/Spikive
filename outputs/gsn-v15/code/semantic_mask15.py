"""Transport final U15 activation IDs through an RGB or FHGS radiance intervention.
The probes are fit in a separate process that has no access to the evaluation selections."""
from data15 import *
import time,sys,zstandard as zstd,torch,gc,gzip
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Z/'history'))
import score15 as s
from train15 import get_params
from collections import defaultdict
D=Z/'semantic'
def restore(x,tag,lab,m):
    p=R/f'probe/{tag}_{lab}'
    z=zstd.ZstdDecompressor().decompress(p.with_suffix('.zst').read_bytes())
    cols=[0,1,2,6,7,8,54,55,56,57,58,59,60]
    v=np.frombuffer(z,dtype='u1').reshape(len(cols),4,len(x)).transpose(2,0,1).copy().view('<u4')[:,:,0]
    a=x.copy();a[:,cols]=(a[:,cols].view('<u4')+v).view('<f4')
    assert sha(a)==p.with_suffix('.sha').read_text() and np.array_equal(a[:,61:93],x[:,61:93])
    for w,q in zip(get_params(m)[:5],[a[:,:3],a[:,55:57],a[:,57:61],a[:,None,6:9],a[:,54:55]]):
        w.copy_(torch.from_numpy(np.ascontiguousarray(q)))
@torch.no_grad()
def replay(sc,t,workers):
    tag=job(sc,t)
    p=Z/f'ply/{sc}/{t}.ply';h,x=ply(p);m=s.from_ply(p,3)
    n=len(x)
    check=json.loads((D/f'{tag}.json').read_text())
    assert check['sha_model']==sha(p.read_bytes()) and check['frozen']==sha(x[:,61:93])
    Q=s.queries(sc)
    pred=s.rows15(sc,t,'U15','U15',Q,n)
    entries=[];color=torch.zeros(n,3,device='cuda');bg=torch.zeros(3,device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    for lab in ('RGB','FHGS'):
        restore(x,tag,lab,m)
        tasks=defaultdict(dict)
        for q in s.expand(Q):
            ids,info=pred[q['q']]
            key=(q['idx'],info['id_sha'])
            item=tasks[q['view']].setdefault(key,(ids,[]))
            item[1].append(len(entries));entries.append(dict(**q,teacher=t,treatment=lab,id_sha=info['id_sha']))
        for v,batch in tasks.items():
            c=s.mkcam(None,(f'{v:04d}.png',*s.cam(sc,v)[1:]));refs={}
            work=list(batch.items());queue=[]
            for k in range(0,len(work),3):
                part=work[k:k+3];color.zero_()
                for j,(_,(ids,_))in enumerate(part):
                    if len(ids):color[torch.as_tensor(ids,dtype=torch.long,device='cuda'),j]=1
                frame=s.render(c,m,pipe,bg,override_color=color)
                if k==0:observed=(frame['rend_alpha'][0]>=.5).cpu().numpy()
                masks=(frame['render']>=.5).cpu().numpy()
                for j,((idx,_),(_,index))in enumerate(part):
                    if idx not in refs:refs[idx]=s.truths(sc,idx,v,observed)
                    queue.append((workers.submit(s.metrics,masks[j],refs[idx]),index));s.flush_finished(queue,entries)
                del frame
            s.flush_finished(queue,entries,True)
    s.save(D/f'{tag}_projection.csv.gz',gzip.compress(s.table(entries),compresslevel=5,mtime=0))
    print('DONE',sc,t,len(entries))
if __name__=='__main__':
    driver=s.setup_device()
    torch.cuda.set_per_process_memory_fraction(1450*2**20/torch.cuda.get_device_properties(0).total_memory)
    pending=[(sc,t)for sc in SCENES for t in FIELDS if not (D/f'{job(sc,t)}_projection.csv.gz').exists()]
    with ThreadPoolExecutor(2)as workers:
        while pending:
            for sc,t in pending.copy():
                if not (D/f'{job(sc,t)}.json').is_file()or not (Z/f'pulse/checks/{job(sc,t)}_U15.json').exists():continue
                replay(sc,t,workers);pending.remove((sc,t));gc.collect();torch.cuda.empty_cache()
            if pending:time.sleep(6)

"""Re-render every recorded pulse prefix in the same CUDA rasterizer as the main metric."""
from data15 import *
import time,gzip,torch,gc
from collections import defaultdict
sys.path.insert(0,str(Z/'history'))
import score15 as s
from frontier15 import slices,names
D=Z/'frontier_cuda';D.mkdir(exist_ok=True)
@torch.no_grad()
def measure(sc,t,method):
    tag=f'{sc}_{t}_{method}';start=time.monotonic()
    path=Z/f'archive/trace/{tag}.npz'
    with np.load(path if path.is_file() else R/f'trace/{tag}.npz')as z:data=dict(z)
    assert sha(data['ids'])==json.loads((Z/f'pulse/checks/{tag}.json').read_text())['variants']['']['ids']
    P=s.path15(sc,t,method);m=s.from_ply(P,3);n=len(m._xyz)
    with gzip.open(Z/f'history/views/{tag}.csv.gz','rt',encoding='utf-8-sig')as f:
        native={(int(r['q']),int(r['view'])):r for r in csv.DictReader(f) if r['method']==method}
    sets=defaultdict(list)
    for item in s.expand(s.queries(sc)):sets[item['view']].append(item)
    proof={int(r['view']):r for r in read(Z/f'history/proof/{tag}_alpha.csv')}
    dep={k:torch.as_tensor(data[k],device='cuda',dtype=torch.long)for k in ('ids','stop','wait')}
    A=torch.zeros((n,3),device='cuda');bg=torch.zeros(3,device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    report=[];curves=[];calls=0
    for view,prompts in sets.items():
        camera=s.mkcam(None,(f'{view:04d}.png',*s.cam(sc,view)[1:]))
        gtmap={};cache={}
        for item in prompts:
            q=item['q'];seed=int(data['seeds'][q]);key=item['idx']
            f=native[q,view];assert seed==int(f['seed'])
            if key not in gtmap:
                truth=s.truth(sc,key,view)
                gtmap[key]=torch.as_tensor(truth,device='cuda',dtype=torch.bool),int(truth.sum())
            gt,area=gtmap[key];assert area==int(f['gt_px'])
            ids,ends,stop,wait=[slices(data,q,k)for k in ('ids','ends','stop','wait')]
            if not len(ends):ends=np.array([0],'<i4')
            assert sha(ids)==f['id_sha']and ends[-1]==len(ids)
            assert len(np.unique(np.r_[ids,stop,wait]))==len(ids)+len(stop)+len(wait)
            token=(key,f['id_sha'],sha(ends),sha(stop),sha(wait))
            if token not in cache:
                seq,hard,slow=[slices({**data,k:dep[k]},q,k)for k in ('ids','stop','wait')]
                A.zero_();A[seq,0]=1;A[hard,1]=1;A[slow,2]=1
                frame=s.render(camera,m,pipe,bg,override_color=A);calls+=1
                if not cache:assert sha(frame['rend_alpha'][0].cpu().numpy())==proof[view]['alpha_sha']
                a,b,w=frame['render']
                on=a>=.5;missing=~on&gt;low=frame['rend_alpha'][0]<.5
                v1=(a+b>=.5)&~on;v2=(a+w>=.5)&~on;v3=(a+b+w>=.5)&~on
                # Bucket definitions use full opacity first. Numerical ties at .5 should not overlap.
                low=low&~v3
                sums=lambda v:v.sum(dtype=torch.int32)
                values=[sums(x)for x in (missing&low,missing&~low&~v3,gt&v1&v2,gt&v1&~v2,gt&v2&~v1,gt&v3&~v1&~v2,gt&v1,~gt&v1,gt&v2,~gt&v2,gt&v3,~gt&v3,on&gt,on&~gt)]
                levels=[]
                for j in range(0,len(ends)-1,3):
                    sizes=ends[j:min(j+3,len(ends)-1)];A.zero_()
                    for dim,size in enumerate(sizes):A[seq[:size],dim]=1
                    value=s.render(camera,m,pipe,bg,override_color=A)['render'][:len(sizes)]>=.5;calls+=1
                    levels.append(torch.stack([(value&gt).sum((1,2),dtype=torch.int32),(value&~gt).sum((1,2),dtype=torch.int32)],1))
                counts=torch.stack(values).cpu().numpy()
                levels.append(torch.stack(values[-2:])[None])
                track=torch.cat(levels,0).cpu().numpy()
                assert len(track)==len(ends) and (np.diff(track,axis=0)>=0).all()
                cache[token]=counts,track
            counts,track=cache[token];tp,fp=map(int,track[-1])
            assert (tp,fp)==(area-int(f['fn']),int(f['fp'])),(tag,view,q,tp,fp,f['fn'],f['fp'])
            assert tp+sum(counts[:6])==area and sum(counts[2:6])==counts[10]
            iou=track[:,0]/(area+track[:,1]);best=int(np.argmax(iou))
            report.append(dict(**item,teacher=t,method=method,seed=seed,area=area,selected=len(ids),veto=len(stop),waiting=len(wait),
              terminal=int(data['terminal'][q]),layers=len(ends)-1,tp=tp,fp=fp,fn=area-tp,**dict(zip(names,counts)),
              iou=iou[-1],best_iou=iou[best],peak_step=best,peak_fp=track[best,1],peak_tp=track[best,0],
              all_iou=(tp+counts[10])/(area+fp+counts[11]),stop_iou=(tp+counts[6])/(area+fp+counts[7]),wait_iou=(tp+counts[8])/(area+fp+counts[9])))
            curves.append(dict(q=q,view=view,area=area,selected=ends.tolist(),tp=track[:,0].tolist(),fp=track[:,1].tolist()))
    assert len(report)==len(native)
    s.save(D/(tag+'_trace.json.gz'),gzip.compress(json.dumps(curves,separators=(',',':')).encode(),compresslevel=4,mtime=0))
    s.save(D/(tag+'.csv.gz'),gzip.compress(s.table(report),compresslevel=4,mtime=0))
    print('verified',tag,len(report),calls,round(time.monotonic()-start,3),flush=True)
if __name__=='__main__':
    driver=s.setup_device()
    torch.cuda.set_per_process_memory_fraction(3900*2**20/torch.cuda.get_device_properties(0).total_memory)
    for sc in SCENES[::-1]:
        for t in FIELDS:
            for method in ('U15','U14'):
                if (D/f'{sc}_{t}_{method}.csv.gz').is_file():continue
                measure(sc,t,method);gc.collect();torch.cuda.empty_cache()

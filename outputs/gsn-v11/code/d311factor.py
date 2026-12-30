"""Same-grid ViT-S/L paired extraction. Factor the historical RGB interpolation out explicitly."""
import d311lift as d
from d311lift import *
from refine8 import guided

@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    rows=[]
    baseline={(r['scene'],int(r['view'])):r for r in read(run_m/'d311_frames.csv')}
    for variant in ('L','S'):
        teacher=load_teacher() if variant=='L' else adapter.load('dinov3','cuda')
        torch.cuda.set_per_process_memory_fraction((2.6*1024**3)/torch.cuda.get_device_properties(0).total_memory)
        for sc in ('scan97','scan24','room','garden','horse','truck','bonsai','lounge'):
            start=time.monotonic()
            views,peak,xy,surface,ref=ray_data(sc)
            coarse=[];sizes=[];inputs=[]
            for v in views:
                rgb=source(sc,v)
                grid=teacher.extract(rgb)['native'].cpu().half()
                if variant=='L':assert sha(grid.numpy())==baseline[sc,v]['feature_fp16']
                coarse.append(grid.float());sizes.append(list(rgb.shape[:2]))
                inputs.append(torch.from_numpy(rgb).float().permute(2,0,1)/255.)
            mu,W=fit(coarse)
            if variant=='L':
                with np.load(run_m/f'd311_pca_{sc}.npz')as z:
                    assert np.array_equal(z['mean'],mu.numpy()) and np.array_equal(z['W'],W.numpy())
            projections=[proj(grid,mu,W)for grid in coarse]
            del coarse
            for guided_mode in (False,True):
                tag=variant+('G'if guided_mode else '')
                grids=[u(guided(p,rgb)if guided_mode else p)for p,rgb in zip(projections,inputs)]
                a=pull(grids,sizes,peak,surface,xy)
                dest=out/f'{sc}_{tag}.bin'
                if tag=='L':assert hashlib.sha256(dest.read_bytes()).hexdigest()==sha(a)
                else:
                    scratch=dest.with_suffix('.part')
                    a.tofile(scratch);scratch.replace(dest)
                r=dict(scene=sc,mode=tag,n=len(a),dimension=32,sha=sha(a),geometry_sha=ref['geometry_sha'],teacher=variant,guided=int(guided_mode),nonzero=int((a*a).sum(1).astype(bool).sum()),allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                rows.append(r);write(run_m/f'd311_sources_{sc}_{tag}.csv',[r])
                del grids,a
            print(sc,variant,'seconds',round(time.monotonic()-start,2),flush=True)
            del inputs,projections
        del teacher;gc.collect();torch.cuda.empty_cache()
    write(run_m/'d311_factor_sources.csv',rows)
    assert torch.cuda.max_memory_reserved()<3*1024**3
    print('peak reserved MiB',torch.cuda.max_memory_reserved()/2**20,flush=True)
if __name__=='__main__':run()

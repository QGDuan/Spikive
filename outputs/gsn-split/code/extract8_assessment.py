"""Held-out RGB forward passes for 2D assessment only. No training-grid writes."""
from extract8 import *
HERE=TMP/'assessment'
TEACHERS=('sam1','sam2','dinov3','radio')
test={(s,int(v))for s,d in plan.items()for v in d['test']}
train={(s,int(v))for s,d in plan.items()for v in d['train']}
assert len(test)==18 and len(train)==120 and test.isdisjoint(train)
assert HERE.resolve()==Path('/dev/shm/gsn8/assessment')
def check_locations(name):
    for root,expected in ((HERE/name,test),(TMP/'grids'/name,train)):
        found={(f.parent.name,int(f.stem))for f in root.glob('*/*.npz')}
        assert found==expected,(name,root,found^expected)

@torch.inference_mode()
def evaluate(name):
    assert name in TEACHERS
    device='cpu' if name in ('dinov3','radio') else 'cuda'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.24)
    model=load(name,device)
    print('loaded',name,device,'threads',torch.get_num_threads(),flush=True)
    old={(x['scene'],int(x['view']),x['layer']):x for x in read(V7/f'metrics/grids_{name}.csv') if x['train']=='0'}
    rows=[]
    for sc,d in plan.items():
        folder=HERE/name/sc;folder.mkdir(exist_ok=True,parents=True)
        assert folder.resolve().is_relative_to(HERE)
        for v in d['test']:
            assert (sc,v)not in train
            dest=folder/f'{v}.npz'
            if not dest.exists():
                src=workspace(sc)/'images_undistorted'/d['files'][str(v)]
                with Image.open(src)as im:rgb=np.array(im.convert('RGB'))
                assert sha(rgb)==old[sc,v,'native']['source']
                t=time.monotonic()
                out=model.extract(rgb)
                data={k:z.detach().cpu().float().numpy().astype('<f2') for k,z in out.items()}
                secs=time.monotonic()-t
                peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda'else 0.
                with dest.with_suffix('.tmp').open('wb')as f:
                    np.savez(f,**data,rgb=np.array(rgb.shape),seconds=secs,peak=peak,sha=sha(rgb))
                dest.with_suffix('.tmp').replace(dest)
                del out,data
            with np.load(dest,allow_pickle=False)as z:
                for k in ('native',)if name in ('dinov3','radio')else ('native','encoder'):
                    a=z[k];o=old[sc,v,k]
                    assert a.shape==tuple(int(o[key])for key in ['C','H','W']) and np.isfinite(a).all()
                    assert z['sha'].item()==o['source'] and a.dtype==np.float16
                    signature=sha(a)
                    rows.append(dict(model=name,scene=sc,view=v,layer=k,C=len(a),H=a.shape[1],W=a.shape[2],
                             source=z['sha'].item(),checksum=signature,v7=o['checksum'],match=int(signature==o['checksum']),
                             seconds=float(z['seconds']),peak_mib=float(z['peak'])))
                    assert signature==o['checksum'],(name,sc,v,k)
                print(name,sc,v,round(float(z['seconds']),3),int(z['peak']),flush=True)
            write(ROOT/f'metrics/extract8_assessment_{name}.csv',rows)
        (folder/'READY').write_text(str(len(d['test']))+'\n')
    assert len(rows)==len(old)and all(x['match']for x in rows)
    check_locations(name)
    (HERE/name/'READY').write_text('18\n')
    print('verified',name,len(rows),flush=True)
def verify():
    count=0
    for name in TEACHERS:
        check_locations(name)
        records=read(ROOT/f'metrics/extract8_assessment_{name}.csv')
        assert all(int(r['match'])==1 for r in records)
        count+=len(records)
    assert count==108
    (HERE/'READY').write_text(json.dumps(dict(frames=18,teachers=4,layers=count,train=120,overlap=0)))
if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    else:evaluate(sys.argv[1])

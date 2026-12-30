from a11_pixels import workspace,load_image,plan,torch,sha,digest,np
from core.gsn_features.sam_family import SAM2
from pathlib import Path
import time,json,csv,inspect
D=Path(__file__).resolve().parent
N=D.parents[1]
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    tracks=read(D/'tracks.csv')
    points=sorted({(r['scene'],int(r['view']),int(r['tx']),int(r['ty']))for r in tracks if int(r['inside'])})
    cfg=json.loads((D.parent/'protocol.json').read_bytes())
    refs={(r['scene'],int(r['view'])):r for r in read(N.parent/'gsn-v15/feature/metrics/sam2_train_test.csv')if r['subset']=='test'}
    sam=SAM2('cuda');pred=sam.predictor
    assert digest(Path(sam.checkpoint))==cfg['weights'] and sha(Path(inspect.getfile(type(pred))).read_bytes())==cfg['predictor_sha']
    recipe=dict(source=sha((D/'tracks.csv').read_bytes()),script=sha(Path(__file__).read_bytes()),prompts=len(points),
        reference=sha((D.parent/'protocol.json').read_bytes()),sam2='one target-camera click at rounded reprojection, argmax self quality',
        policy='no reselection; same foreground 3D IDs. Report every in-frame attempt plus same-winner and strict correspondence subsets. Approximate EWA depths flagged. Macro by object.')
    lock=D/'protocol.json'
    if lock.exists():assert json.loads(lock.read_bytes())==recipe
    else:lock.write_text(json.dumps(recipe,indent=1))
    rows=[]
    for sc,v in sorted(set((s,v)for s,v,*_ in points)):
        d=plan[sc];assert v in d['test'] and v not in d['train']
        loc=workspace(sc)/'images_undistorted'/d['files'][str(v)]
        rgb=load_image(loc);h,w=rgb.shape[:2];r=refs[sc,v]
        assert (h,w)==(int(r['height']),int(r['width'])) and sha(rgb)==r['rgb']
        pred.set_image(rgb);results={}
        for s,view,x,y in points:
            if (s,view)!=(sc,v):continue
            assert 0<=x<w and 0<=y<h
            masks,score,_=pred.predict(point_coords=np.array([[x,y]],dtype='f4'),point_labels=np.ones(1,dtype='i4'),multimask_output=True,normalize_coords=True)
            assert masks.shape==(3,h,w) and np.isfinite(score).all()
            k=int(np.argmax(score));mask=masks[k].astype(bool)
            results[f'{x}_{y}']=np.packbits(mask)
            rows.append(dict(scene=sc,view=v,tx=x,ty=y,H=h,W=w,k=k,quality=float(score[k]),area=int(mask.sum()),hit=int(mask[y,x]),sha=sha(results[f'{x}_{y}']),source=loc,rgb=r['rgb']))
        pred.reset_predictor()
        dest=D/f'{sc}_{v}.npz'
        if not dest.exists():np.savez_compressed(dest,**results)
        with np.load(dest)as a:
            assert set(a.files)==set(results)and all(np.array_equal(a[k],q)for k,q in results.items())
        print(sc,v,len(results),flush=True)
    assert len(rows)==len(points)
    with (D/'reference.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()


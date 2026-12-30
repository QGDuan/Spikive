"""Official SAM 2.1 single-image path. Only raw image and one positive XY.
No access to 3D predictions, spatial priors, category names, other clicks or old masks.
"""
from a11_pixels import workspace,load_image,plan,torch,sha,digest,np
from core.gsn_features.sam_family import SAM2
from pathlib import Path
import time,json,csv,inspect,sys
D=Path(__file__).resolve().parent
N=D.parent
def read(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as fh:
        o=csv.DictWriter(fh,list(rows[0]));o.writeheader();o.writerows(rows)
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(6.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    qfile=N/'eval/query19.csv'
    assert sha(qfile.read_bytes())==json.loads((N/'eval/plan19.json').read_bytes())['queries_sha']
    raw=[(r['scene'],int(r['src']),int(r['q']),int(r['x']),int(r['y']))for r in read(qfile)]
    assert len(raw)==len(set(raw))==300
    images=read(N.parent/'gsn-v15/feature/metrics/sam2_train_test.csv')
    refs={(r['scene'],int(r['view'])):r for r in images if r['subset']=='test'}
    model=SAM2('cuda');pred=model.predictor
    weights=digest(Path(model.checkpoint))
    assert not model.model.training and not any(p.requires_grad for p in model.model.parameters())
    assert weights=='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
    recipe=dict(checkpoint=model.checkpoint,weights=weights,predictor=inspect.getfile(type(pred)),predictor_sha=sha(Path(inspect.getfile(type(pred))).read_bytes()),
        script=sha(Path(__file__).read_bytes()),query_sha=sha(qfile.read_bytes()),methods_sha=sha((N/'metrics/lock.json').read_bytes()),
        positive=1,multimask=True,choice='argmax SAM2 predicted quality only, first tie. Never filter a miss or re-pick.',
        official_pixel='predict(normalize_coords=True), unscaled integer [x,y], full-resolution masks at logit > 0',
        iou='Full source image; per-click intersection / union, empty union scored zero, all points included. Equally weight clicks per object, objects per set, four fields per object. No oracle choice.',
        secondary='Keep each mask separately for audits. Compare quality ranks only, never select on agreement.',
        role='post hoc paired metric requested after the original segmentation protocol was locked')
    lock=D/'protocol.json'
    if lock.exists():assert json.loads(lock.read_bytes())==recipe
    else:lock.write_text(json.dumps(recipe,indent=1))
    rows=[];info=[]
    for sc,v in sorted(set((s,v)for s,v,*_ in raw)):
        d=plan[sc];assert v in d['test'] and v not in d['train']
        loc=workspace(sc)/'images_undistorted'/d['files'][str(v)]
        rgb=load_image(loc);h,w=rgb.shape[:2];ref=refs[sc,v]
        assert weights==ref['weight'] and (h,w)==(int(ref['height']),int(ref['width'])) and sha(rgb)==ref['rgb']
        proof=next(r for r in read(N/f'eval/proof/{sc}_sam1_U16.csv')if int(r['view'])==v)
        assert (h,w)==(int(proof['height']),int(proof['width']))
        pred.set_image(rgb)
        results={}
        for s,view,q,x,y in raw:
            if (s,view)!=(sc,v):continue
            assert 0<=x<w and 0<=y<h
            masks,score,logits=pred.predict(point_coords=np.array([[x,y]],dtype='f4'),point_labels=np.ones(1,dtype='i4'),multimask_output=True,normalize_coords=True)
            assert masks.shape==(3,h,w) and np.isfinite(score).all() and np.isfinite(logits).all()
            masks=masks.astype(bool);k=int(np.argmax(score))
            results[str(q)]=np.packbits(masks.reshape(3,-1),axis=1)
            mask=masks[k]
            rows.append(dict(scene=sc,view=v,q=q,x=x,y=y,H=h,W=w,k=k,quality=float(score[k]),area=int(mask.sum()),hit=int(mask[y,x]),sha=sha(results[str(q)][k]),
                             **{f'quality_{i}':float(score[i])for i in range(3)},**{f'size_{i}':int(masks[i].sum())for i in range(3)}))
        pred.reset_predictor()
        dest=D/f'{sc}.npz'
        if not dest.exists():np.savez_compressed(dest,**results)
        with np.load(dest)as f:
            assert set(f.files)==set(results) and all(np.array_equal(f[k],m)for k,m in results.items())
        info.append(dict(scene=sc,view=v,source=loc,rgb=sha(rgb),height=h,width=w,clicks=len(results),pack=sha(dest.read_bytes())))
        print(sc,v,h,w,len(results),round(torch.cuda.max_memory_reserved()/2**20),flush=True)
    assert len(rows)==300 and len(info)==8
    save('images.csv',info);save('reference.csv',rows)
    print('SAM2 masks',len(rows),'containing the click',sum(r['hit']for r in rows))
if __name__=='__main__':run()


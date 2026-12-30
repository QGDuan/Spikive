"""Load one signed V32 RGB + camera pair as an FHGS CameraPacket. Does not start training."""
from optics32 import N,SCENES,read,prepare,sensor,math,np,torch
from core.protocols import CameraPacket
from functools import lru_cache
@lru_cache(maxsize=4)
def plan(scene,split):
    if scene not in SCENES or split not in ('train','test'):raise ValueError('Expected known scene and train or test')
    q=read(N/'accurate'/scene/'input.json')
    if split=='train':
        keys=set(q['train']);rows=q['cameras']
    else:
        keys=set(q['held']+q['unused']);rows=read(N/'metrics/calibrated'/scene/'tested.json')
    if set(q['train'])&set(q['held']+q['unused']) or set(map(int,rows))!=keys:
        raise ValueError('Invalid split manifest')
    _,inputs=prepare(scene,split=='train')
    if set(inputs)!=keys:raise ValueError('Input IDs changed')
    return inputs,rows
def packet(scene,view,*,split='train'):
    raw,records=plan(scene,split)
    if view not in raw:raise ValueError(f'View {view} not in {scene} {split}')
    img,c=sensor(scene,raw[view],1920)
    old=records[str(view)]
    if any(old[k]!=c[k]for k in ['K','R','T','image_size','size','raw_name','model','file_sha','rgb_sha','extrinsic']):
        raise ValueError('Mismatched camera or input bytes')
    w,h=c['size'];fx,fy,cx,cy=c['K']
    if not np.allclose([cx,cy],[w/2,h/2],rtol=0,atol=1e-5):
        raise ValueError('Off-axis camera requires a full projection matrix')
    return CameraPacket(colmap_id=view,uid=view,R=np.asarray(c['R']).reshape(3,3).T.copy(),T=np.asarray(c['T']),
        FoVx=2*math.atan(w/(2*fx)),FoVy=2*math.atan(h/(2*fy)),image_name=c['raw_name'],width=w,height=h,
        image=torch.from_numpy(img).permute(2,0,1).contiguous().float()/255.,split=split,optimizable_pose=False,
        metadata={'scene':scene,'view':view,'K':c['K'][:],'source_model':c['model'],'source_sha':c['file_sha'],
                  'rgb_sha':c['rgb_sha'],'extrinsic':c['extrinsic'],'source_image_id':c['official_image_id']})
if __name__=='__main__':
    import cv2,time,json
    from core.camera import Camera
    torch.set_num_threads(1);cv2.setNumThreads(1)
    results=[]
    for s in SCENES:
        if not(N/'metrics/calibrated'/s/'tested.json').exists():continue
        q=read(N/'accurate'/s/'input.json')
        for kind,i in [('train',q['train'][0]),('test',q['held'][0])]:
            p=packet(s,i,split=kind)
            assert p.semantic is None and p.split==kind and list(p.image.shape)==[3,p.height,p.width]
            m=Camera(p.colmap_id,p.R,p.T,p.FoVx,p.FoVy,image=p.image,image_name=p.image_name,uid=p.uid,device=torch.device('cpu'))
            assert np.allclose(m.camera_center.numpy(),-p.R@p.T,atol=2.e-5)
            assert np.isclose(p.width*.5/math.tan(m.FoVx/2),p.metadata['K'][0])
            assert np.isclose(p.height*.5/math.tan(m.FoVy/2),p.metadata['K'][1])
            try:packet(s,i,split='test'if kind=='train'else'train')
            except ValueError:pass
            else:raise AssertionError('Camera split bypassed')
            results.append(dict(**p.metadata,split=kind,size=[p.width,p.height]))
        print(s,'pass',flush=True)
    if len(results)==24:(N/'qa/packets.json').write_text(json.dumps(results,indent=1)+'\n')

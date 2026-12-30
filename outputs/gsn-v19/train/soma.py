"""One intrinsic offset per physical mother; descendants share it.
A separate centered innovation residual from the 15 training views only.
"""
from project18 import *
import tempfile
H=Path('/dev/shm/gsn19')
def task2(pair):
    sc,t=pair;tag=sc+'_'+t
    d=S.parent/f'metrics/fit/{tag}.json'
    info=json.loads(d.read_bytes())
    ref=json.loads((S/f'checks/{tag}.json').read_bytes())
    tic=time.monotonic()
    f,x=spatial12.readcloud(sc,t)
    parent=np.load(RAM/f'ply/{sc}/{t}.parent.npy')
    z=np.load(OUT/f'gsn-v16/compact/spread/{tag}.npz')['codes']
    n=len(z)
    assert sha(z)==info['address'] and sha(parent)==info['parent'] and sha(f)==info['feature']
    c=z[parent];mass=(1./np.bincount(parent)[parent]).astype('f')
    cams=read_cameras_binary(workspace(sc)/'cameras.bin')
    frames={int(Path(i.name).stem):i for i in read_images_binary(workspace(sc)/'images.bin').values()}
    num=np.zeros(n);den=np.ones(n)
    with tempfile.TemporaryDirectory(dir=H/'tmp') as tmp:
        dr=Path(tmp);(dr/'eval/rays').mkdir(parents=True)
        obs=prepare.observe(sc,t,x,dr)
        assert obs['peak']==ref['peak'] and obs['xy']==ref['xy']
        with np.load(dr/f'eval/rays/{sc}.npz')as rays:
            for i,(v,xy,pk)in enumerate(zip(obs['views'],rays['xy'],rays['peak'])):
                cam=cams[frames[v].camera_id]
                a,q,masks,ix,w=response(file(sc,t,v),int(cam.width),int(cam.height),xy,pk,c,mass,True)
                assert sha(np.rint(255*a.clip(0,1)).astype('u1'))==ref['train'][i]['response']
                # E[activation | group responds]. Remove group mean for each view.
                prob=a*a*q; r=prob.sum(1)
                prob/=np.maximum(r[:,None],1.e-9)
                expect=(prob*a).sum(1)
                active=np.flatnonzero(w>0)
                val=np.zeros(len(c),'f')
                if t.startswith('sam'):
                    book=np.ascontiguousarray(masks.T)
                    for start in range(0,len(active),4096):
                        j=active[start:start+4096]
                        val[j]=np.einsum('ij,ij->i',prob[c[j]],book[ix[j]],dtype='f')
                else:
                    labels=masks.argmax(0)
                    loc=ix[active]
                    val[active]=prob[c[active],labels[loc]]*masks[labels[loc],loc]
                num+=np.bincount(parent,w*(val-expect[c]),minlength=n)
                den+=np.bincount(parent,w*(r[c]>0),minlength=n)
    # Solve the equality-constrained ridge problem. Only observed mothers.
    obs=(den>1)&(z!=0)
    mean=np.bincount(z,num*obs,minlength=K)/np.bincount(z,den*obs,minlength=K).clip(1)
    b=(num/den-mean[z])*obs
    offset=(b*1.5*info['joint']['weights'][1]).astype('<f4')
    assert np.max(np.abs(np.bincount(z,den*b)))<1.e-5 and np.isfinite(offset).all()
    offset.tofile(H/f'fit/{tag}.soma')
    info['files']['soma']=sha(offset)
    info['soma']=dict(n=n,observed=int(obs.sum()),plus=int((b>0).sum()),minus=int((b<0).sum()),std=float(offset.std()),elapsed=time.monotonic()-tic)
    d.with_suffix('.stmp').write_text(json.dumps(info,indent=1));d.with_suffix('.stmp').replace(d)
    print(tag,info['soma'],flush=True)
if __name__=='__main__':
    prepare.build()
    with ThreadPoolExecutor(4)as pool:
        list(pool.map(task2,[(s,t)for t in ['dinov3','radio','sam1','sam2']for s in 'scan97 scan24 room bonsai lounge horse garden truck'.split()]))

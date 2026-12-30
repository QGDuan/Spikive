"""CPU replay with no live U16 or dataset dependency. Default mode verifies without writing PLYs."""
from archive23 import J,R,MODES,load,save,original,digest,SCENES,FIELDS,job,sha,export21
from solver23 import ARMS,fit
from pathlib import Path
import sys,os,json,tempfile,gc,io,argparse
import numpy as np
import zstandard as zstd

def source(s,t,private=True):
    if not private:return original(s,t)
    sys.path.insert(0,str(J.parents[1]/'gsn-v16/code'))
    from archive16 import restore
    sys.path.pop(0)
    with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:
        previous=export21.U16
        try:
            export21.U16=Path(tmp)/'field'
            restore(s,t,export21.U16)
            return original(s,t)
        finally:export21.U16=previous
def recalibrate(prefix,info):
    family=prefix.with_suffix('.npz').read_bytes()
    assert sha(family)==info['normal_sha']
    deviations=[]
    with np.load(io.BytesIO(family),allow_pickle=False) as m:
        group=m['group']
        assert sum(group)==15 and np.array_equal(group,[v in info['train']for v in info['views']])
        for arm in ARMS:
            w,meta=fit(m['full']if arm=='Self23'else m['loo'],group,arm!='Mean23')
            a=info['arms'][arm]
            deviations.append(float(np.max(np.abs(w-a['solution']['w']))))
            cost=np.array(a['training'])/np.array(info['base'])-1.
            previous=[np.mean(cost[x])for x in (group,~group)if x.any()]
            assert np.allclose(previous,a['guard'][-1]['relative'],rtol=1.e-10,atol=1.e-12)and max(previous)<=0
    assert max(deviations)<1.e-8
    return max(deviations)

def recovery(s,t,mode,src,dest=None,selected='Native23'):
    prefix=J/'color'/mode/job(s,t)
    info=json.loads(prefix.with_suffix('.json').read_text())
    assert all(sha((J/k).read_bytes())==v for k,v in info['script'].items())
    packed=prefix.with_suffix('.zst').read_bytes()
    assert sha(packed)==info['payload']
    buf=zstd.ZstdDecompressor().decompress(packed)
    q=np.frombuffer(buf,'u1').reshape(len(ARMS),3,2,-1)
    data=q.transpose(0,3,1,2).copy().view('<f2')[:,:,:,0].astype('<f4')
    h,x,idx,roots,meta=load(s,t,mode,src)
    assert data.shape==(3,len(src[1]),3) and np.max(np.abs(data))*.28209479177387814<=2/255+5.e-6
    assert np.array_equal(x[:,6:9].view('u4'),src[1][idx,6:9].view('u4'))
    assert meta['ply_sha']==info['frozen'] and meta['feature_sha']==info['feature_sha']
    assert np.array_equal(x[:,61:].view('u4'),src[1][idx,61:].view('u4'))
    assert sha(idx)==info['u16_index'] and np.array_equal(roots,src[2][idx])
    err=recalibrate(prefix,info)
    checks={}
    for arm,z in zip(ARMS,data):
        y=x.copy();y[:,6:9]+=z[idx]
        checks[arm]=digest(h,y)
        assert checks[arm]==info['arms'][arm]['sha']
        if arm==selected and dest:
            out=Path(dest)/mode/arm
            p=out/s/(t+'.ply')
            if any(p.parent.glob(t+'.*')):raise FileExistsError(p)
            extra=dict(arm=arm,geometry_mode=mode,u16_index=info['u16_index'],train=meta['train'],
                       rgb_calibration=info['views'],steps=meta['steps'],d19=meta['d19'],frozen=info['frozen'])
            check=save(out,s,t,h,y,roots,extra)
            np.save(p.with_suffix('.u16.npy'),idx)
            assert check['ply_sha']==checks[arm] and check['feature_sha']==info['feature_sha']
            assert check['parent_sha']==meta['parent_sha']
    return dict(scene=s,teacher=t,mode=mode,count=len(idx),uids=len(src[1]),weight_error=err,
         feature_sha=info['feature_sha'],u16_index=info['u16_index'],parent_sha=meta['parent_sha'],
         d19=meta['d19'],frozen=info['frozen'],**checks)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('all',*MODES))
    p.add_argument('--scene',choices=SCENES,nargs='+',default=SCENES)
    p.add_argument('--teacher',choices=FIELDS,nargs='+',default=FIELDS)
    p.add_argument('--arm',choices=ARMS,default='Native23')
    p.add_argument('--dest',type=Path)
    p.add_argument('--shared',action='store_true')
    p.add_argument('--record',action='store_true')
    a=p.parse_args()
    for s in a.scene:
        for t in a.teacher:
            modes=[mode for mode in (MODES if a.mode=='all'else[a.mode])
               if mode=='FrozenShort'or(t=='sam1'and s in ('horse','scan97'))]
            if not modes:continue
            src=source(s,t,not a.shared)
            for mode in modes:
                proof=recovery(s,t,mode,src,a.dest,a.arm)
                if a.record:
                    assert not a.shared
                    file=J/'replay'/mode/(job(s,t)+'.json')
                    file.parent.mkdir(parents=True,exist_ok=True)
                    if file.exists():assert proof==json.loads(file.read_text())
                    else:file.write_text(json.dumps(proof,indent=1))
                print(s,t,mode,proof['count'],proof[a.arm],flush=True)
            del src
            gc.collect()


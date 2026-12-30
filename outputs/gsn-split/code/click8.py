"""Pick a pixel in a calibrated image and save a 3-D selection from the archived models.
No training cache, label access or GPU. Requires the prior V5/V6 graph archives.
"""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,re,sys,tempfile,time,zipfile
import numpy as np
from scipy.special import expit
from scipy.spatial.transform import Rotation
import dtu_scene
import export8 as model
import base8 as b
import fast8

CHECK=model.check

def read_cameras(sc):
    with zipfile.ZipFile(model.V5/'checkpoints/relief'/f'{sc}.zip')as z:
        config=json.loads(z.read('config.json'))
    sys.path.insert(0,config['project'])
    from libs.colmap.colmap import read_cameras_binary,read_images_binary
    root=Path(config['workspace'])
    cams=read_cameras_binary(root/'cameras.bin')
    out={}
    for im in read_images_binary(root/'images.bin').values():
        c=cams[im.camera_id]
        key=int(Path(im.name).stem)
        CHECK(c.model=='PINHOLE' and key not in out,'unsupported or duplicate camera')
        out[key]=(im.name,int(c.width),int(c.height),c.params,im.qvec2rotmat(),im.tvec)
    return out

def pick_maps(sc,a,queries):
    cams=read_cameras(sc)
    axes=Rotation.from_quat(a[:,[58,59,60,57]]).as_matrix()[:,:,:2]*np.exp(a[:,55:57].astype(float))[:,None,:]
    geo=np.ascontiguousarray(a[:,:3]),axes,expit(a[:,54].astype(float))
    picked={}
    with tempfile.TemporaryDirectory() as td:
        fun=dtu_scene.build(Path(td))
        for src in sorted(set(q[0]for q in queries)):
            CHECK(src in cams,'unknown camera, use --views to list calibrated images')
            cam=cams[src]
            ids=dtu_scene.render(fun,geo,cam,1,False)[0]
            for v,x,y in queries:
                if v==src:
                    CHECK(0<=x<cam[1] and 0<=y<cam[2],'pixel outside source image')
                    picked[v,x,y]=int(ids[y,x])
    return picked

def decoder(sc,name,a,learned=False):
    label=name+'_refine'
    prior=b.MODELS/label
    stop=b.MODELS/(label+'_cascade')
    z=b.j.Decoder(sc,threads=1)
    b.data.rebind(z,np.ascontiguousarray(a[:,61:93]))
    z.f.f.flags.writeable=False
    z.frozen_sha=b.j.digest(z.f.f)
    meta=json.loads((stop/f'surface_{sc}.json').read_text())
    for path in [prior/'selector',stop/'stop']:
        sha=hashlib.sha256(path.with_suffix('.bin').read_bytes()).hexdigest()
        CHECK(sha==json.loads(path.with_suffix('.json').read_text())['sha256'],'incorrect weights')
    proof=dict(teacher=label,scene=sc,width=32,semantics=z.frozen_sha,graph=b.j.digest(z.p.remote),
            tokens=b.j.digest(z.p.buf),surface=b.j.digest(z.surface),window=b.j.digest(z.p.model[0]),
            selector=hashlib.sha256((prior/'selector.bin').read_bytes()).hexdigest())
    CHECK(all(meta[k]==v for k,v in proof.items()),'graph or feature mismatch')
    z.params['joint']=np.fromfile(stop/'stop.bin','<f4')
    z.prompts=fast8.Anchor(z,prior,standard=True)
    z.learned=learned
    if learned:
        import reliability8
        reliability8.bind(z,name)
    return z

def infer(z,seed):
    t=time.perf_counter_ns()
    ids=z.clicks([seed],'joint',1,mode=11 if z.learned else 1)[0]
    ms=(time.perf_counter_ns()-t)/1e6
    CHECK((seed==-1 and not len(ids)) or (seed>=0 and len(ids) and int(ids[0])==seed),'invalid result')
    return ids,dict(seed=int(seed),n=len(ids),layers=len(z.trace[0]),decode_ms=ms,sha256=b.j.digest(ids))

def subset(h,a,ids,path):
    dest=path.with_suffix('.npy')
    CHECK(path.suffix.lower()=='.ply' and not path.exists() and not dest.exists(),'need a new .ply path with a free .npy sidecar')
    head=re.sub(b'element vertex [0-9]+',f'element vertex {len(ids)}'.encode(),h,count=1)
    model.fieldnames(head,len(ids))
    with path.open('xb')as f:
        f.write(head)
        a[ids].tofile(f)
    with dest.open('xb')as f:np.save(f,ids,allow_pickle=False)

def verify(sc,name,h,a,z):
    # Benchmark-only readback. The inference entry point requires no labels.
    if z.learned:
        with (b.MET/'reliability8_views.csv').open(encoding='utf-8-sig')as f:
            rows=[dict(r,n=r['n1'],used_seed=r['picked'])for r in csv.DictReader(f)if r['method']==name and r['scene']==sc and r['src']==r['view']]
    else:
        with gzip.open(b.ROOT/f'delivery_eval/{sc}.csv.gz','rt')as f:
            rows=[r for r in csv.DictReader(f)if r['method']==name and r['geometry']=='teacher' and r['mode']=='repick' and r['source']=='True']
    queries=[tuple(int(r[c])for c in ('src','x','y'))for r in rows]
    picks=pick_maps(sc,a,queries)
    CHECK(len(rows)>0,'missing reference')
    for q,r in zip(queries,rows):
        ids,info=infer(z,picks[q])
        CHECK(picks[q]==int(r['used_seed']) and len(ids)==int(r['n']) and info['sha256']==r['sha256'],f'drift in {sc} {name} {q}')
    print(sc,name,len(rows),'validated',flush=True)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene',choices=model.SCENES)
    cli.add_argument('teacher',nargs='?',choices=model.ARMS[1:])
    modes=cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--views',action='store_true')
    modes.add_argument('--verify',action='store_true')
    modes.add_argument('--pixel',nargs=3,type=int,metavar=('CAMERA','X','Y'))
    modes.add_argument('--seed',type=int)
    cli.add_argument('--learned',action='store_true',help='activate the learned conditional reliability gate')
    cli.add_argument('--out',type=Path)
    opt=cli.parse_args()
    sc=opt.scene
    if opt.views:
        for k,c in sorted(read_cameras(sc).items()):print(k,*c[:3])
        return
    if opt.teacher is None and not opt.verify:cli.error('specify an image teacher')
    for name in ([opt.teacher] if opt.teacher else model.ARMS[1:]):
        h,a=model.restore(sc,name)
        z=decoder(sc,name,a,opt.learned)
        if opt.verify:
            verify(sc,name,h,a,z)
        else:
            q=tuple(opt.pixel) if opt.pixel else None
            seed=opt.seed if q is None else pick_maps(sc,a,[q])[q]
            ids,report=infer(z,seed)
            if opt.out:subset(h,a,ids,opt.out)
            print(json.dumps(dict(scene=sc,teacher=name,learned=opt.learned,pixel=q,**report)))
        z.prompts=None
        del z,a

if __name__=='__main__':main()

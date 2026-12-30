"""Historical point replay only. No adaptation, fit or data writes outside scale/.
Compares the actual 09:16/12:58 JS defaults, 3 archived decoders, and
independent SAM1/SAM2 V12 and V13 projected with the same camera and cutoff.
"""
from pathlib import Path
import csv,os,sys,hashlib,subprocess,json,gc
from types import SimpleNamespace
import numpy as np, cv2,torch
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1];RUN=OUT.parent/'work/interactive'
OLD=OUT/'gsn-rbf-pulse';AD=OUT/'gsn-adaptive';V=OUT/'gsn-v13'
sys.path.insert(0,str(RUN/'corrected'))
from score_rbf import Suite,native,setup_device
from temporal import Temporal
from cuda_check import mkcam,from_ply
from libs.colmap.colmap import read_cameras_binary,read_images_binary
from core.renderer import render
from bench import fnv
from history14_ui import picks
import non_diff_mechanism
assert str(RUN/'corrected') in non_diff_mechanism._C.__file__
steps={'room':8500,'scan97':10000,'scan24':35000,'truck':5500,'bonsai':5500,'garden':5500,'horse':5500,'lounge':5500}
suites=('pulse_gate','check','relay')
def read(file):
    with file.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def key(r):return tuple(r[k] for k in ('scene','direction','idx','click','src','x','y','view'))
def cases(rows):return {key(r):r for r in rows}
def write(f,rows):
    with f.open('w',encoding='utf-8-sig')as fd:
        w=csv.DictWriter(fd,list(rows[0]));w.writeheader();w.writerows(rows)
def web(sc,Q):
    data=json.dumps([[int(r[k])for k in ('src','x','y')]for r in Q]).encode()
    buf=np.frombuffer(subprocess.check_output(['node','history14.cjs',sc],input=data),'<i4')
    k=0
    for r in Q:
        seed,n,bank=buf[k:k+3];k+=3
        assert seed==int(r['seed']),(seed,r)
        yield buf[k:k+n].copy(),'bank' if bank else 'gsn'
        k+=n
    assert k==len(buf)
def edge(a,d):return a & ~cv2.erode(a.view('uint8'),np.ones((3,3),'u1'),iterations=d,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
def iou(a,b):
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))
def edges(a):return [edge(a,d) for d in (1,2,round(0.02*np.hypot(*a.shape)))]
def widen(e):return cv2.dilate(e.view('uint8'),np.ones((3,3),'u1'),iterations=2).astype(bool)
def metrics(a,gt,base):
    b=edges(a)
    p=np.count_nonzero(b[0]&base[3])/max(np.count_nonzero(b[0]),1)
    r=np.count_nonzero(base[0]&widen(b[0]))/max(np.count_nonzero(base[0]),1)
    tp=np.count_nonzero(a&gt);px=np.count_nonzero(a);g=np.count_nonzero(gt)
    return dict(iou=tp/(px+g-tp),precision=tp/max(px,1),recall=tp/g,px=px,gt_px=g,fp=px-tp,fn=g-tp,
                biou2=iou(b[1],base[1]),biou02=iou(b[2],base[2]),boundary_p2=p,boundary_r2=r,boundary_f2=2*p*r/max(p+r,1e-12),
                edge_len=np.count_nonzero(b[0]),gt_edge_len=np.count_nonzero(base[0]),components=cv2.connectedComponents(a.view('uint8'),connectivity=8)[0]-1)
def current(sc,t,v,R):
    base=V/'metrics'/f'p11_ids/{sc}_{t}_W{v}.npz'
    a=np.load(base)
    ids,off=a['ids'],a['offsets']
    assert len(R)==len(off)-1
    ret={}
    for j,(k,r) in enumerate(R.items()):
        pred=ids[off[j]:off[j+1]]
        assert int(r['picked'])==a['seeds'][j] and r['sha256']==hashlib.sha256(pred).hexdigest(),(j,k)
        ret[k[:-1]]=pred
    return ret
def run(sc,current_rows,prior,fn):
    path=RUN/'scenes'/sc
    folder=RUN/f'adaptive/guided/{sc}/samples/{steps[sc]}'
    cfg=json.loads((path/'config.json').read_text())
    root=Path(cfg['workspace'])
    cameras=read_cameras_binary(root/'cameras.bin');views=read_images_binary(root/'images.bin')
    view={}
    for im in views.values():
        cam=cameras[im.camera_id]
        view[str(int(Path(im.name).stem))]=(im.name,int(cam.width),int(cam.height),cam.params,im.qvec2rotmat(),im.tvec)
    A=cases(r for r in read(AD/f'metrics/results_guided_{sc}.csv') if r['method']=='guarded')
    refs={k:cases(r for r in v if r['scene']==sc) for k,v in current_rows.items()}
    refs.update({k:{x:r for x,r in rt.items() if x[0]==sc} for k,rt in prior.items()})
    refs['guarded']=A
    for k,v in refs.items():assert v.keys()==A.keys(), (sc,k,len(v),len(A),set(A)-set(v))
    query=lambda M:{k:v for k,v in M.items() if v['source']=='True'}
    Q=list(query(refs['relay']).values())
    ids={k:{} for k in ('web',*suites,'guarded')}
    for t in ('sam1','sam2'):
        for v in (12,13):
            name=f'W{v}_{t}'; ids[name]=current(sc,t,v,query(refs[name]))
    prev=Suite(path,list(suites),fn)
    cont=Temporal(sc,folder/'net',AD/f'models/{sc}_guided_temporal.bin','guarded')
    tags={}
    for r,(actual,tag) in zip(Q,web(sc,Q),strict=True):
        k=key(r);c=k[:-1]
        ids['web'][c]=actual;tags[c]=tag
        pred=prev.decode(int(r['seed']))
        pred['guarded']=cont.click(int(A[k]['seed']))
        for name,(a,_,_)in pred.items():
            ids[name][c]=a
            assert len(a)==int(refs[name][k]['n']) and fnv(a)==int(refs[name][k]['hash']),(sc,k,name,len(a))
    del cont,prev
    gc.collect();torch.cuda.empty_cache()
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda')
    rows=[]
    # All choices are now immutable. Only now load the reference masks.
    for file,methods in [(root/cfg['model'],['web',*suites]),(folder.parents[1]/f'gs_model/gs_{steps[sc]}.ply',['guarded']),
                         *[(V/f'ply/{sc}/{t}.ply',[f'W12_{t}',f'W13_{t}'])for t in ('sam1','sam2')]]:
        model=from_ply(file,3)
        n=len(model._xyz)
        color=torch.zeros((n,3),device='cuda')
        for v in sorted({k[-1]for k in A}):
            camera=mkcam(root,view[v]); geom={}
            hit=picks(sc,v,methods[0],path,folder,V)
            assert int(hit.max())<n
            for k,r in A.items():
                if k[-1]!=v:continue
                idx=r['idx'];src=r['src']; loc=f"{sc}_{idx}_{v}.npz"
                if idx not in geom:
                    with np.load(RUN/'rbf/evaluation'/loc) as data:gt=data['gt'].astype(bool)
                    boundary=edges(gt);geom[idx]=(gt,[*boundary,widen(boundary[0])])
                gt,base=geom[idx]
                for start in range(0,len(methods),3):
                    chunk=methods[start:start+3];color.zero_()
                    for j,name in enumerate(chunk):
                        a=ids[name][k[:-1]]
                        if len(a):color[torch.as_tensor(a,dtype=torch.long,device='cuda'),j]=1
                    z=render(camera,model,pipe,bg,override_color=color)
                    mask=(z['render']>=.5).cpu().numpy()
                    for j,name in enumerate(chunk):
                        val=metrics(mask[j],gt,base)
                        flags=np.zeros(n+1,bool)
                        flags[ids[name][k[:-1]]]=True
                        assert hit.shape==gt.shape
                        visible=flags[hit]
                        probe=metrics(visible,gt,base)
                        ui={'ui_'+f:q for f,q in probe.items() if f not in ('gt_px','gt_edge_len')}
                        ui['ui_vs_alpha']=iou(mask[j],visible)
                        ui['ui_only']=np.count_nonzero(visible&~mask[j])
                        ui['alpha_only']=np.count_nonzero(mask[j]&~visible)
                        ref=refs['relay' if name=='web' else name][k]
                        if r['source']=='True':
                            assert int(ref.get('picked',ref['seed']))==int(hit[int(r['y']),int(r['x'])]),(sc,v,k,name)
                        if name!='web':
                            assert all(abs(float(ref[f])-val[f])<1.e-11 for f in ('iou','precision','recall','gt_px','fp','fn')), (name, k,ref['iou'],val['iou'])
                        if r['click']=='0' and r['direction']=='A' and name in (*suites,'guarded'):
                            old=RUN/('adaptive/masks/guided' if name=='guarded' else 'rbf/evaluation')/loc
                            with np.load(old) as data:assert np.array_equal(data[name].astype(bool),mask[j]),(name,k)
                        info={f:r[f]for f in ('scene','direction','idx','click','src','x','y','view','source','name','size')}
                        rows.append(dict(**info,method=name,mode=tags[k[:-1]] if name=='web' else name,seed=ref.get('picked',ref['seed']),N=n,n=len(ids[name][k[:-1]]),
                                         width=gt.shape[1],height=gt.shape[0],**val,**ui))
                    del z
            del camera
        del model,color;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==len(A)*len(ids)
    print(sc,len(A),len(rows),round(torch.cuda.max_memory_reserved()/2**20),'MiB peak',flush=True)
    return rows
@torch.no_grad()
def main():
    driver=setup_device()
    torch.cuda.set_per_process_memory_fraction(3.6*2**30/torch.cuda.get_device_properties(0).total_memory)
    fn=native()
    current_rows={f'W{v}_{t}':[r for r in read(V/f'metrics/p11_W{v}_views.csv')if r['teacher']==t]for t in ('sam1','sam2')for v in (12,13)}
    prior={m:cases(read(OLD/f'metrics/scores_{m}.csv'))for m in suites}
    output=[]
    for sc in sys.argv[1:] or ('horse','room','scan97','bonsai','truck','lounge','garden','scan24'):
        output+=run(sc,current_rows,prior,fn)
    f='history14_raw.csv' if not sys.argv[1:] else 'history14_smoke.csv'
    write(HERE/f,output)
if __name__=='__main__':main()

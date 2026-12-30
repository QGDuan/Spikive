"""Extra diagnostic phase: keep xyz, rotations, alpha, scales and semantics
fixed. Refresh the appearance DC coefficients and M/B in separate optimizers.
RBF edges, visibility tables and clicked IDs stay valid because geometry is fixed.
This late-stage test is deliberately reported separately from the main budget.
"""
import sys, os, time, json, csv, ctypes as ct, tempfile, subprocess, hashlib
from pathlib import Path
from stage5 import cfg,net,post,path_for,OUT,SCENES,ready,TMP
import numpy as np

def adjust(sc,iterations=60,arm='v5'):
    assert arm in ('v5','clean','uniform','relief','retain')
    tag='' if arm=='v5' else arm+'_'
    cfg(arm,sc)
    import torch
    import score_rbf as S
    from pulse5 import Pulse5
    from online import learn_loss
    from PIL import Image
    from temporal import Temporal
    from scale_relative import ScaleRelative
    from eval_extended import all_masks,pick,fnv
    from core.optimization.losses import LossComputer
    t0=time.perf_counter();driver=S.setup_device()
    torch.cuda.set_per_process_memory_fraction(.145)
    path=path_for(arm,sc)
    R=S.Renderer(path)
    import non_diff_mechanism
    assert str(S.RUN/'corrected') in non_diff_mechanism._C.__file__
    P=Pulse5(arm,sc);d=P.d;n=P.n
    orig=P.model.copy()
    with tempfile.TemporaryDirectory() as td:
        so=Path(td)/'episode.so'
        subprocess.run(['g++','-O3','-shared','-fPIC','-std=c++17',str(OUT/'code/episode.cpp'),'-o',str(so)],check=True)
        fun=ct.CDLL(str(so)).episodes
        p,u=ct.c_void_p,ct.c_uint32
        fun.argtypes=[p,ct.c_char_p,p,u,u,p,p];fun.restype=None
    views=json.loads((path/'meta.json').read_text())['token_views']
    assert len(views)==15
    # Each epoch has exactly one copy of every one of the 15 training views.
    order=np.random.default_rng(124).permutation(views).tolist()
    cams={}
    for v in views:
        c=R.camera(v)
        target=R.c['workspace']/f'images_undistorted/{v:04d}.png'
        rgb=np.asarray(Image.open(target).convert('RGB'),dtype='f4')/255.
        teacher=torch.load(R.c['workspace']/f'semantics/{v:04d}.pt',map_location='cpu',weights_only=True)
        assert rgb.shape[:2]==tuple(teacher.shape[1:])==(c.image_height,c.image_width)
        c.set_image(torch.from_numpy(rgb).permute(2,0,1).contiguous())
        c.set_semantic(teacher)
        cams[v]=c
    m=R.m
    m._features_dc.requires_grad_(True)
    baseline_dc=m._features_dc.detach().clone()
    fixed=[m._semantic,m._xyz,m._rotation,m._scaling,m._opacity]
    ref=[a.detach().clone() for a in fixed]
    opt=torch.optim.Adam([m._features_dc],lr=2.5e-4)
    loss=LossComputer(.2,0.,0.)
    train=np.random.default_rng(19519).choice(n,iterations*32+256,replace=False).astype('u4')
    # Histogram evidence is independent of appearance, labels or inference.
    # An auxiliary bank of disjoint emitters measures the fixed-arrival proxy.
    def episode(seed,H):
        stats=np.zeros(8,'u8')
        fun(d.graph.ctypes.data,d.buf,seed.ctypes.data,len(seed),8192,H.ctypes.data,stats.ctypes.data)
        return stats
    def accuracy(H,policy):
        # Crossing benefit over synchronous local firing. Never used for fitting.
        hist=H.reshape(n,3,7,2)
        win=np.array([0,1,3]);b=np.array([0,1,25,40,53,67,80])
        result=[0,0,0,0]
        for i,t in enumerate(win):
            for j,x in enumerate(b):
                yes=(policy[0]>=t)&(policy[1]<=x)
                for label in [0,1]:
                    row=hist[:,i,j,label]
                    for y,relevant in enumerate([~yes,yes]):
                        result[2*label+y]+=int(row[relevant].sum())
        return result
    h=np.zeros((n,42),'f4'); rows=[]
    for t in range(1,iterations+1):
        v=order[(t-1)%len(order)]
        cam=cams[v]
        pkg=R.render(cam,m,R.pipe,R.bg)
        out=loss(pkg,cam,t)
        opt.zero_grad(set_to_none=True);out['total'].backward();opt.step()
        assert not m._semantic.requires_grad
        if t%5==0:
            probes=train[32*(t-5):32*t]
            stats=episode(probes,h)
            learned=learn_loss(torch.from_numpy(h).cuda()).T.contiguous().cpu().numpy()
            has=h.sum(1)>0
            P.model[:,has]=learned[:,has]
            rows.append(dict(step=t,camera=v,supported=int(has.sum()),wait=int((P.model[0]>0).sum()),
                  stop=int((P.model[1]>0).sum()),relay=int((P.model[2]!=53).sum()),votes=int(stats[5]+stats[6]),
                  lag0=int(stats[1]),delayed=int(stats[2:5].sum()),rgb=float(out['rgb'].detach())))
        cam.release_gpu_cache()
        del pkg,out
    assert all(torch.equal(a,b) and a.grad is None for a,b in zip(fixed,ref))
    delta=float((m._features_dc.detach()-baseline_dc).abs().mean())
    assert delta>0 and np.isfinite(delta)
    h.fill(0);episode(train[-256:],h)
    q={'default':accuracy(h,np.zeros_like(orig)),'online':accuracy(h,orig),'aligned':accuracy(h,P.model)}
    model=OUT/f'models/aligned_{tag}{sc}.bin'
    P.model.tofile(model)
    # Save the only modified geometry-file attribute, separately from the checkpoint.
    np.savez_compressed(OUT/f'models/aligned_dc_{tag}{sc}.npz',dc=m._features_dc.detach().cpu().numpy())
    meta=dict(n=n,scene=sc,training=iterations,fit_emitters=len(train)-256,validation_emitters=256,
              avg_dc_change=delta,exact_geometry=True,exact_features=True,model_sha256=hashlib.sha256(P.model).hexdigest(),
              confusion_TN_FP_FN_TP=q,view_order=order,elapsed=time.perf_counter()-t0,**rows[-1])
    model.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    S.save(OUT/f'metrics/aligned_steps_{tag}{sc}.csv',rows)
    print('fit',json.dumps(meta),flush=True)
    if os.environ.get('GSN5_FIT_ONLY')=='1':return
    # Labels and click files first touched here.
    with torch.no_grad():
        cand=ScaleRelative(sc,d,path,policy=P.model)
        marks=[z for z in S.cases(False) if z['scene']==sc]
        seeds={t:pick(path,t) for t in set(z['src'] for z in marks)}
        labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
        scores=[]
        old={(int(r['idx']),r['direction'],int(r['click']),int(r['view'])):r for r in S.read(OUT/f'metrics/eval_{arm}_{sc}.csv') if r['method']=='same'}
        for z in marks:
            name,size,env,views=labels[z['idx']]
            seed=int(seeds[z['src']][z['y'],z['x']])
            row=dict(**z,arm=arm,name=name,size=size,env=env)
            row['seed']=seed
            choices={'same':d.click(seed,'same')}
            trace={'same':d.trace()}
            for k,code in [('aligned','joint'),('aligned_lag','joint_lag'),('aligned_stop','joint_stop'),('aligned_oldroute','online')]:
                choices[k]=P.click(seed,code);trace[k]=P.trace()
            choices['aligned_scale']=(cand.click(seed,base=choices['aligned'][0])['relative'],)
            trace['aligned_scale']={}
            for v,(gt,neg) in views.items():
                A,pix=all_masks(R,v,choices)
                c=old[z['idx'],z['direction'],z['click'],v]
                assert seed==int(c['seed']) and abs(float(c['iou'])-S.score(pix['same']>=.5,gt)['iou'])<1e-10
                if z['direction']=='A' and z['click']==0:
                    save=TMP/'aligned_masks'/arm;save.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(save/f"{sc}_{z['idx']}_{v}.npz",**{k:v>=.5 for k,v in pix.items()})
                for k,raw in pix.items():
                    if k=='same':continue
                    pred=raw>=.5;ids=choices[k][0]
                    scores.append({**row,'view':v,'source':v==z['src'],'method':k,'n':len(ids),'hash':fnv(ids),
                         **S.score(pred,gt),'norm_iou':S.score((A>.05)&(raw>=.5*A),gt)['iou'],
                         'coverage':(A[gt]>=.5).mean(),'gt_px':int(gt.sum()),'bleed':int((pred&neg).sum()) if neg is not None else '',
                         **{kk:trace[k].get(kk,0) for kk in ('delayed','blocked','checked','second','different_relay')}})
        S.save(OUT/f'metrics/aligned_{tag}{sc}.csv',scores)
        for name in trace:
            a=[z['iou'] for z in scores if z['method']==name and z['direction']=='A' and not z['click'] and (z['source'] or z['size']=='dtu')]
            if a:print(name,round(np.mean(a)*100,3))
        print('elapsed',time.perf_counter()-t0,'peak',torch.cuda.max_memory_reserved()/2**20)
def queue():
    for sc in SCENES:
        if (OUT/f'metrics/aligned_{sc}.csv').exists():continue
        while not ready('eval','v5',sc):time.sleep(5)
        print('start',sc,flush=True)
        with (OUT/f'logs/aligned-{sc}.log').open('w') as f:
            subprocess.run([sys.executable,'-u',__file__,sc],check=True,stdout=f,stderr=subprocess.STDOUT)
        print('OK',sc,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='queue':queue()
    else:adjust(sys.argv[1],arm=sys.argv[2] if len(sys.argv)>2 else 'v5')

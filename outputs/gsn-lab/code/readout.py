"""Anticipate visible nonlocal parts via training-only prompted masks.
The direct oracle reference needs SAM decoder calls, and is never deployed.
"""
from generate import *
from test_scene import setup_device
from collections import defaultdict
def persist(path,results):
    with path.open('w',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,list(results[0]));w.writeheader();w.writerows(results)
def atoms(base,r,obs,seeds):
    n=len(obs['conf'][0]);num=len(seeds)
    for j,ix in enumerate(obs['views']):
        a=np.load(base/'lab'/r.name/f'grid{ix}.npz')
        b=np.load(base/'lab'/r.name/f'direct{ix}.npz')
        assert np.array_equal(seeds,b['seeds'])
        h,w=a['masks'].shape[2],256
        q=a['quality'][:,0];st=a['stable'][:,0]
        ix0=np.maximum(0,seeds)
        p=obs['locations'][j]
        y,x=np.minimum(h-1,p[:,1].astype('f4')*h/a['dims'][0]).astype(int),np.minimum(w-1,p[:,0].astype('f4')*w/a['dims'][1]).astype(int)
        Y,X=y[ix0],x[ix0]
        sam=np.unpackbits(b['masks'],axis=-1)
        qs=b['quality']
        dm=sam[np.arange(num),qs.argmax(1)]
        best=qs.max(1)
        conf=obs['conf'][j]
        m=np.unpackbits(a['masks'][:,0],axis=-1)
        yes=m[:,Y,X]
        near=((a['pts'][:,None]/4-np.stack([X,Y],1)[None])**2).sum(2)
        area=m.sum((1,2))
        opts={'close':-(near**.5)/30+q[:,None],'quality':q[:,None]+0*near,'balanced':.8*q[:,None]+.2*st[:,None]-np.sqrt(near)/150,'large':.8*q[:,None]+.2*st[:,None]+.028*np.log(1+area[:,None])-np.sqrt(near)/320}
        grid={}
        for key,f in opts.items():
            top=(f-10*(1-yes)-10*(area[:,None]>.75*w*h)).argmax(0)
            good=(yes[top,np.arange(num)]>0)&(area[top]<.75*h*w)
            grid[key]=(m[top][:,y,x].astype('f4'),q[top]*good)
        # Original bank without merging, selected by q only.
        yield conf,dm[:,y,x].astype('f4'),best,grid
def methods(base,r,obs,seeds):
    n=obs['conf'].shape[1]
    result=defaultdict(lambda:[np.zeros((len(seeds),n),'f4'),np.zeros((len(seeds),n),'f4')])
    for c,dm,q,grid in atoms(base,r,obs,seeds):
        weight=np.minimum(c[np.maximum(seeds,0),None],c[None,:])
        for name,(v,z) in dict(grid,direct=(dm,q)).items():
            u=weight*np.maximum(0,z-.40)[:,None]*1.9
            result[name][0]+=u*v
            result[name][1]+=u
    return result
def variant(seed,net):
    return net.click(seed)[0] if seed>=0 else np.empty(0,'i4')
def report(rows):
    for k in dict.fromkeys(z['method'] for z in rows):
        z=[x for x in rows if x['method']==k]
        print(k,*[round(float(np.mean([t['iou'] for t in z if (s=='all' or t['size']==s or t['click']==0 and s=='center') and (s=='all' or t['click']==0)])),4) for s in ['center','small','large','all']],round(float(np.mean([t['cross'] for t in z if t['click']==0 and t['cross']!=''])),4))
@torch.no_grad()
def probe(base):
    driver=setup_device();rows=[]
    for k,(src,tgt) in PAIRS.items():
        r=base/'scenes'/k
        obs=observations(r)
        tri=trials(r);seed=np.array([x[2] for x in tri])
        cand=methods(base,r,obs,seed);ren=Renderer(r);B=second(r)
        net=engine(r/'extended/ray_instant_snn.npz')
        for cnt,(i,j,s) in enumerate(tri):
            info,gt,pts=list(entries(r))[i]
            local=variant(s,net)
            for kind,(yes,w) in cand.items():
                z=yes[cnt];mass=w[cnt]
                keep=(z>=.53*mass)&(z>=.27)
                for m in ([kind,kind+'_union',kind+'_mix'] if kind in ('balanced','direct','quality') else [kind]):
                    pick=keep.copy()
                    if m.endswith('union'):pick[local]=True
                    if m.endswith('mix'):pick[local]=((mass[local]<1)|(z[local]>=.2*mass[local]))
                    if s<0:pick[:]=False
                    else:pick[s]=True
                    ids=np.flatnonzero(pick).astype('i4')
                    u=ren.mask(src,ids);v=ren.mask(tgt,ids) if i in B else None
                    rows.append(dict(**info,click=j,method=m,seed=s,n=len(ids),**score(u,gt),cross=iou(v,B[i]) if i in B else ''))
        print(k,flush=True);persist(LAB/'metrics/pilot.csv',rows);del cand,ren
    report(rows)
if __name__=='__main__':probe(Path(sys.argv[1]))

"""Independent implementation for the two-focal-length published Mip PINHOLE.
Check the isotropic case against selfcheck.system before measuring. All units: pixels at 1280 width.
"""
from selfcheck import *
import csv
def read(f):return json.loads(f.read_bytes())
def residual(K,pts,R,T,width):
    fx,fy,cx,cy=K
    def rays2(z):
        xy=(z-[cx,cy])/[fx,fy]
        return np.concatenate([xy,np.ones_like(xy[...,:1])],-1)
    a=rays2(pts[:,:,:2]);b=rays2(pts[:,:,2:])
    y=a@R.transpose(0,2,1);t=T[:,None,:]
    g=np.cross(t,y);h=np.cross(b,t)
    # Gradients in actual pixel coordinates, including unequal fx,fy.
    dx=(h@R)[...,:2]/[fx,fy];dy=g[...,:2]/[fx,fy]
    scale=1280/width/np.sqrt(np.maximum(dot(dx,dx)+dot(dy,dy),1.e-20))
    r=dot(g,b)*scale
    rot=np.cross(y,h);tr=np.cross(y,b)
    tr-=dot(tr,t)[...,None]*t
    return r,np.concatenate((rot,tr),-1)*scale[...,None]
def solve(K,data,valid):
    pts=data['points'];R=data['R'].copy();T=data['T'].copy()
    w,h,f,cx,cy,k=m=data['model']
    split=np.arange(pts.shape[1])[None]%3==2
    train=valid&~split;g=valid&split
    # Validate units against the independent isotropic camera implementation.
    x,j=residual([f,f,cx,cy],pts,R,T,w)
    y,k0=system(np.zeros(5),m,pts,R,T)
    assert np.allclose(x,y,atol=1.e-5) and np.allclose(j,k0[:,:,:6],atol=1.e-5)
    for it in range(17):
        r,A=residual(K,pts,R,T,w)
        robust=max(.72,3*.74**it)
        weights=train/(1+(r/robust)**2)
        at=A.transpose(0,2,1)*weights[:,None,:]
        b=-at@r[...,None]
        step=np.linalg.solve(at@A+np.eye(6)[None]*(120 if it<4 else 3),b)[...,0]
        step*=np.minimum(1.,.20/(np.linalg.norm(step,axis=1,keepdims=True)+1e-8))
        R=Rotation.from_rotvec(step[:,:3]).as_matrix()@R
        T+=step[:,3:];T/=np.linalg.norm(T,axis=1,keepdims=True)
    rad=np.linalg.norm(pts.reshape(len(R),-1,2,2)-[cx,cy],axis=-1).max(2)/np.hypot(w/2,h/2)
    e=abs(residual(K,pts,R,T,w)[0])
    return dict(all=summary(e[g]),center=summary(e[g&(rad<.45)]),outer=summary(e[g&(rad>=.72)]))
def test():
    rows=[];bundle=read(L/'source/mip.json');tt=read(L/'radial.json')
    full={}
    for s in sorted(read(L.parent/'data/calibration.json')):
        o=read(L/(s+'.json'))['arms']
        dat=np.load(L/(s+'.npz'))
        w,h,f,cx,cy,k=dat['model']
        a,b=o['raw'],o['archived']
        if s in tt:
            strategy='TT RADIAL';ref='TT 0.7w'
            q=[.7*w,.7*w,w/2,h/2]
            d=solve(q,dat,dat['valid'])
            assert tt[s]['selected']
            c=tt[s]['epipolar']
        else:
            strategy='Mip PINHOLE';ref='old f, zero k'
            meta=bundle['cameras'][s+'/sparse/0/cameras.bin']['cameras'][0]
            q=np.array(meta['params'])*np.tile([w,h]/np.array(meta['size']),2)
            c=solve(q,dat,dat['valid']);d=a
        assert c['all']['n']==b['all']['n']==d['all']['n']
        row=dict(scene=s,source=strategy,base=ref,tests=c['all']['n'])
        for label,item in [('base',d),('archive',b),('active',c)]:
            for r in ['all','outer','center']:
                row[label+'_'+r]=item[r]['median'] if item[r] else None
                row[label+'_p80_'+r]=item[r]['p80'] if item[r] else None
            row[label+'_within_1px']=item['all']['inlier_rate']
        full[s]=dict(reference=d,archived=b,active=c)
        print(s,*[round(row[k+'_all'],4)for k in ['base','archive','active']],*[round(row[k+'_outer'],4) if row[k+'_outer']else None for k in ['base','archive','active']],flush=True)
        rows.append(row)
    (L/'crosscheck.json').write_text(json.dumps(full,allow_nan=False,indent=1)+'\n')
    with (L/'crosscheck.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':test()

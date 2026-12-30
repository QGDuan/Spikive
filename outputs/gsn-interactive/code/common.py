from pathlib import Path
import cv2, numpy as np, torch, json, csv, sys
from types import SimpleNamespace
from dtu_scene import config,inputs
from native import Fast, FastGraph
from binary import Graph
from pulse import Network
from fit import Evidence,gates
from extra import fixed12
from cuda_check import mkcam,from_ply
from regions import PAIRS

ROOT=Path(__file__).resolve().parents[1]
TARGETS=json.loads((ROOT/'code/targets.json').read_text())
def csvsave(name,rows):
    with (ROOT/'metrics'/name).open('w',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,list(rows[0]));wr.writeheader();wr.writerows(rows)
def rgb(path):
    return cv2.imread(str(path))[:,:,::-1].copy()
def getimage(r,ix):return rgb(r/'scene/images_undistorted'/f'{ix:04d}.png')
def entries(r):
    
    im=getimage(r,PAIRS[r.name][0])
    h,w=im.shape[:2]
    masks=[]
    for name,pts in TARGETS[r.name]:
        a=np.zeros((h,w),np.uint8)
        cv2.fillPoly(a,[np.array(pts,dtype='i4').reshape(-1,2)],1)
        masks.append(a)
    used=np.zeros_like(a)
    for i in sorted(range(len(masks)),key=lambda i:masks[i].sum()):
        masks[i][used>0]=0
        used|=masks[i]
    for i,((name,_),a) in enumerate(zip(TARGETS[r.name],masks)):
        d=cv2.distanceTransform(a,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        y,x=np.unravel_index(d.argmax(),d.shape)
        assert d[y,x]>0
        points=[(int(x),int(y))]
        ys,xs=np.where(d>=d.max()*.40)
        for vx,vy in ((1,-1),(-1,1),(-1,-1),(1,1)):
            val=(xs-x)*vx+(ys-y)*vy
            for q in np.argsort(-val,kind='stable'):
                u,v=int(xs[q]),int(ys[q])
                if (u,v) not in points:
                    points.append((u,v));break
        assert len(points)==5
        yield dict(scene=r.name,idx=i,name=name,area=float(a.mean()),size='small' if a.mean()<=.02 else 'large',env='in' if r.name in ('room','bonsai','lounge') else 'out'),a.astype(bool),points
def iou(u,v):return float(np.count_nonzero(u&v)/max(1,np.count_nonzero(u|v)))
def score(u,v):
    pos=int(np.count_nonzero(u))
    hit=int(np.count_nonzero(u&v));actual=int(np.count_nonzero(v))
    return dict(iou=hit/(pos+actual-hit),precision=hit/max(1,pos),recall=hit/actual,px=pos,fp=pos-hit,fn=actual-hit)
def engine(p):
    return Fast(Network.load(p)) if p.stem.endswith(('_snn','_fixed')) else FastGraph(Graph.load(p))
def dtumodel(r):
    dest=r/'models';dest.mkdir(exist_ok=True)
    if not (dest/'knn.npz').exists():
        net,sim=fixed12(r/'obs')
        Graph.compile(gates(net,sim>=.85)).save(dest/'knn.npz')
    for kind,name in [('ray','gsn'),('knn','matched')]:
        ev=Evidence(r/'data',kind)
        Graph.compile(gates(ev.net,ev.score('votes')>=.75)).save(dest/(name+'.npz'))
        if kind=='ray':Graph.compile(gates(ev.net,ev.score('views')>=.8)).save(dest/'features.npz')
class Renderer:
    def __init__(self,r):
        self.r=r
        self.c=c=config(r/'config.json')
        _,feature,views=inputs(c)
        self.v={int(Path(t[0]).stem):t for t in views}
        self.m=from_ply(c['workspace']/c['model'],3)
        assert np.array_equal(self.m._semantic.cpu().numpy(),feature)
        from core.renderer import render
        self.render=render
        self.pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
        self.bg=torch.zeros(3,device='cuda')
        self.rgb=torch.zeros((len(feature),3),device='cuda')
        self.cam={}
    def camera(self,t):
        if t not in self.cam:self.cam[t]=mkcam(self.c['workspace'],self.v[t])
        return self.cam[t]
    def photo(self,t):
        return self.render(self.camera(t),self.m,self.pipe,self.bg)['render'].clamp(0,1).permute(1,2,0).cpu().numpy()
    def mask(self,t,ids):
        self.rgb.zero_()
        self.rgb.index_fill_(0,torch.as_tensor(ids,device='cuda',dtype=torch.long),1.)
        z=self.render(self.camera(t),self.m,self.pipe,self.bg,override_color=self.rgb)
        return (z['render'][0]>=.5).cpu().numpy()
def mark(im,m,pt=None,col=(32,240,196)):
    out=im.copy()
    out[m]=.52*out[m]+.48*np.array(col)
    ct,_=cv2.findContours(m.astype('u1'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out,ct,-1,col,1,cv2.LINE_AA)
    if pt:
        for rad,c,w in [(11,(13,17,26),3),(9,(255,248,244),2),(5,(255,164,24),-1)]:cv2.circle(out,pt,rad,c,w,cv2.LINE_AA)
    return out
if __name__=='__main__':
    run=Path(sys.argv[1])
    for key in ['scan97','scan24']:dtumodel(run/'scenes'/key)

def second(r):
    im=getimage(r,PAIRS[r.name][1]);h,w=im.shape[:2]
    ann=json.loads((ROOT/'code/second.json').read_text())[r.name]
    assert len(ann)==len(TARGETS[r.name])
    out={}
    for i,pts in enumerate(ann):
        if pts:
            a=np.zeros((h,w),np.uint8)
            cv2.fillPoly(a,[np.array(pts,dtype='i4').reshape(-1,2)],1)
            out[i]=a.astype(bool)
    seen=np.zeros((h,w),bool)
    for i in sorted(out,key=lambda i:out[i].sum()):
        out[i][seen]=False;seen|=out[i]
    return out

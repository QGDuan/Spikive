from common import *
from ablate import adapt,sparse
from test_scene import save_mask
from test_dtu import refs,mask
def make(r):
    for topology,k in [('ray','pulse'),('knn','near_pulse')]:
        ev=Evidence(r/'data',topology);p=ev.score('votes')
        w=np.where(p>=.75,p+.14,np.where(p>=.55,.375+.625*(p-.55),0))
        dn=r/'extended';dn.mkdir(exist_ok=True)
        sparse(ev,w,adapt(ev,p),0.).save(dn/(('ray' if topology=='ray' else 'near')+'_instant_snn.npz'))
@torch.no_grad()
def run(base):
    rows=[]
    for name in ('scan24','scan97'):
        r=base/'scenes'/name;make(r)
        pick=np.load(r/'obs/pick23.npz')['ids'];shape=pick.shape
        ren=Renderer(r)
        panes=json.loads((ROOT/'code/panes.json').read_text())['test']
        n=16 if name=='scan24' else 1
        nets={}
        for i in range(n):
            if n==1:x,y=498,376
            elif i==8:x,y=619,439
            else:x,y=np.array(panes['23'][i]).reshape(-1,2).mean(0).round().astype(int)
            s=int(pick[y,x])
            for method in ['gsn','matched','knn','gsn_check','matched_check','gsn_snn','ray_instant_snn','near_instant_snn']:
                p=r/('extended' if 'instant' in method else 'models')/(method+'.npz')
                if method not in nets:nets[method]=engine(p)
                ids,wave,reads=nets[method].click(s)
                for t in ([23,43] if n==16 else [23,43,1,14]):
                    shape=ren.v[t][2],ren.v[t][1]
                    gt=mask(shape,panes[str(t)][i]) if n==16 else refs(t,shape)[1]
                    other=np.logical_or.reduce([mask(shape,a) for j,a in enumerate(panes[str(t)]) if i!=j]) if n==16 else refs(t,shape)[2]&~gt
                    u=ren.mask(t,ids)
                    if i==8 or n==1:save_mask(ROOT/'figures'/name/f'{t}_{method}.png',u)
                    rows.append(dict(scene=name,idx=i,x=x,y=y,seed=s,method=method,view=t,n=len(ids),waves=len(wave),reads=reads,bleed=int((u&other).sum()),**score(u,gt)))
        csvsave('dtu_pulse.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]))

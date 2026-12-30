from readout import *
from context import Context
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
@torch.no_grad()
def probe(base):
    driver=setup_device();rows=[]
    for k in list(PAIRS)+['scan24','scan97']:
        r=base/'scenes'/k;C=Context(k)
        tri=trials(r)
        ren=Renderer(r)
        src=PAIRS.get(k,[23])[0]
        refs=list(entries(r)) if k in PAIRS else None
        npz=r/'extended/ray_instant_snn.npz'
        net=engine(npz);p=Network.load(npz)
        n=len(p.Bn)
        A=csr_matrix((np.ones(len(p.W),'B'),p.dst,p.row),(n,n))
        allg=ren.mask(src,np.arange(n,dtype='i4'))
        for i,j,s in tri:
            L=variant(s,net);l=np.zeros(n,bool);l[L]=1
            g,a,w,v=C.predict(s);den=max(1,len(L))
            h=breadth_first_order(A,s,return_predecessors=False) if s>=0 else np.empty(0,'i4')
            ext=p.dst[(~l[p.dst])&np.repeat(l,np.diff(p.row))]
            frac=lambda x:round(float(x),4)
            stats=dict(local=len(L),global_n=int(g.sum()),views=v,ratio=frac(g.sum()/den),contained=frac(g[L].sum()/den),border=len(ext),rim=frac(len(ext)/den),avg=frac((a[g]/np.maximum(w[g],1)).mean()) if g.any() else 0,reach=len(h))
            if refs:
                info,gt,pts=refs[i]
                row=dict(**info,click=j,seed=s,**stats,local_iou=iou(ren.mask(src,L),gt),global_iou=iou(ren.mask(src,np.flatnonzero(g)),gt),ceiling=score(ren.mask(src,h),gt)['recall'],all_ceiling=score(allg,gt)['recall'])
                rows.append(row)
            if j==0:
                print(k[:3],info['name'] if refs else i,*stats.values(),*(round(row[z],2) for z in ['local_iou','global_iou','ceiling','all_ceiling']) if refs else [])
        persist(LAB/'metrics/connectivity.csv',rows)
if __name__=='__main__':probe(Path(sys.argv[1]))

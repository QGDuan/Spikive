"""Smoke test new candidate dictionaries with existing held-out weights, without reading labels.
Excluded from the final results; used to detect empty or exploding sets before the fit ends."""
from g10_predict import *
from g10_sh import variants,set_graph
def diagnostic(sc,t,kind):
    z=load(sc,t,kind);seeds=get_seeds(sc,t)
    g,_,r=variants(sc,z)
    set_graph(z,g,r)
    z.params['joint']=model('locedge',t,sc,False)
    for tag in ('normal','consensus'):
        z.prompts=Calibrated(z,'CA')if tag=='consensus'else fast8.Anchor(z,neutral(),True)
        ids=[z.clicks([int(seed)],'joint',1,mode=13)[0] for seed in seeds]
        xyz=E.restore(sc,'rgb')[1][:,:3]
        print(sc,t,kind,tag,len(ids),np.mean(list(map(len,ids))),[len(x)for x in ids[::5]],np.round(np.std(xyz[ids[0]],0),4),flush=True)
    z.prompts=None
if __name__=='__main__':
    for sc in sys.argv[1:]:
        for kind in ('locbias','dualtree'):
            for t in T[2:]:diagnostic(sc,t,kind)

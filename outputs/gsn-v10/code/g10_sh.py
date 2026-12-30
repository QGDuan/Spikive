"""A positive first-order spherical correlation kernel fitted to each node's measured neighbours."""
from g10 import *
def moments(sc,z):
    with np.load(TMP/f'net/{sc}/geo.npz')as geo:adj=geo['adj']
    if os.getenv('GSN10_SOURCE')=='safe':
        from g10_geometry import geometry
        a,_=geometry(sc,z.prompt_teacher)
    else:
        from g10_geometry import legacy
        a=legacy(sc,'rgb')
    xyz=a[:,:3].astype('f8');del a
    sh=np.empty((z.n,7),'f8')
    for lo in range(0,z.n,32768):
        r=slice(lo,lo+32768);j=adj[r]
        d=xyz[j]-xyz[r,None]
        d/=np.maximum(1.e-20,np.sqrt((d*d).sum(2,keepdims=True)))
        num=np.zeros(j.shape,'f8');den=np.zeros_like(num)
        for w in z.f.winner:
            k=w[j]
            num+=(k==w[r,None])&(k!=0)
            den+=(k>0)&(w[r,None]>0)
        q=num/np.maximum(1.,den)
        sh[r,0]=q.sum(1)
        sh[r,1:4]=(d*q[:,:,None]).sum(1);sh[r,4:]=d.sum(1)
    return sh,xyz,adj
def edgeweights(z,sh,xyz,adj,amplitude=False):
    graph=z.p.graph.copy();relay=z.p.remote.copy()
    for lo in range(0,z.n,16384):
        stop=min(z.n,lo+16384)
        for g,only_local in ((graph,True),(relay,False)):
            row=g[2:z.n+3]
            edges=g[z.n+3+int(row[lo]):z.n+3+int(row[stop])]
            idx=np.repeat(np.arange(lo,stop),np.diff(row[lo:stop+1]))
            j=edges>>12
            u=xyz[j]-xyz[idx]
            u/=np.maximum(1.e-20,np.sqrt((u*u).sum(1,keepdims=True)))
            a=sh[idx]
            num=a[:,0]+(a[:,1:4]*u).sum(1)
            den=12.+(a[:,4:]*u).sum(1)
            q=(num/np.maximum(1.e-20,den)).clip(0.,1.)
            # Preserve exactly constant fields under round-off.
            q[q>1-1.e-10]=1
            w=(4095*q).astype('u4') if amplitude else 2048+(2047*q).astype('u4')
            w[(adj[idx,:4]==j[:,None]).any(1)]=4095
            edges[:]=(j<<12)|w
    return graph,relay
def set_graph(z,graph,relay):
    z.prompts=None
    z.p.graph=z.p.d.graph=graph
    z.p.remote=z.p.d.remote=relay
    z.f.row=graph[2:z.n+3]
    z.f.edges=graph[z.n+3:]
    z.prompts=fast8.Anchor(z,neutral(),True)
    from g10_evidence import bind
    bind(z)
def variants(sc,z,amplitude=False):
    sh,xyz,adj=moments(sc,z)
    old=z.p.remote
    graph,relay=edgeweights(z,sh,xyz,adj,amplitude)
    # Keep the completely saturated links across agreeing cameras as a control.
    local=old.copy()
    for lo in range(0,z.n,16384):
        stop=min(z.n,lo+16384);row=local[2:z.n+3]
        j=slice(z.n+3+int(row[lo]),z.n+3+int(row[stop]))
        idx=np.repeat(np.arange(lo,stop),np.diff(row[lo:stop+1]))
        loc=(adj[idx]==(local[j]>>12)[:,None]).any(1)
        local[j][loc]=relay[j][loc]
    proof(sc,z.prompt_teacher+'_'+z.meta['branch']+'_sh'+('_amplitude' if amplitude else '')+('_safe' if os.getenv('GSN10_SOURCE')=='safe' else ''),dict(scene=sc,teacher=z.prompt_teacher,source=z.meta['relay'],
            moments=sha(sh),local=sha(graph),relay=sha(relay),hybrid=sha(local),changed=int((old!=relay).sum())))
    return graph,relay,local

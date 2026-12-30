"""Post-hoc exact paired decomposition. Uses the released point sets only after projection."""
from analysis import ARMS, J, M, collect, save, kitchen, pd, np
from verify import ROOTS, sha
from contextlib import ExitStack
PAIRS=[(1,0),(2,0),(2,1),(1,3),(4,1),(2,4),(4,3),(3,0)]
LOOKUP=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(axis=1,dtype='u1')
def nbits(a):return int(LOOKUP[a].sum())
def increments(t0,t1,f0,f1,a,nt,lt,nf,lf):
    assert a>0
    assert t1-t0==nt-lt and f1-f0==nf-lf
    # Symmetric finite difference of I(t,f)=t/(a+f), in percentage points.
    wt=50*(1/(a+f0)+1/(a+f1));wf=50*(t0+t1)/((a+f0)*(a+f1))
    out=dict(delta_pp=100*(t1/(a+f1)-t0/(a+f0)),tp_pp=wt*(nt-lt),fp_pp=wf*(lf-nf),
        new_tp_pp=wt*nt,lost_tp_pp=-wt*lt,new_fp_pp=-wf*nf,lost_fp_pp=wf*lf)
    assert abs(out['delta_pp']-out['tp_pp']-out['fp_pp'])<1e-9
    return out
def main():
    v=collect(ARMS)
    cells=[]
    for s,ss in v.groupby('scene'):
        with ExitStack() as stack:
            cache={t:stack.enter_context(np.load(M/t/(s+'.npz')))for t in ('baseline','trial')}
            for b,bs in ss.groupby('batch'):
                inputs={'V0.0':np.load(J/'frozen'/b/f'{s}.npz')['V0.0']}
                with np.load(J.parent/'predictions'/b/f'{s}.npz') as z:inputs.update({k:z[k]for k in z.files})
                for view,vs in bs.groupby('view'):
                    with np.load(ROOTS[b]/f'references/{s}_{view}.npz')as ref:
                        for i,q in vs.groupby('i'):
                            info={r.arm:r for r in q.itertuples(index=False)}
                            r=info['V0.0']
                            truth=ref[f'{r.x}_{r.y}'][r.k]
                            pred={a:cache['baseline'if a=='V0.0'else'trial'][f.mask]for a,f in info.items()}
                            assert sha(truth)==r.ref and all(sha(u)==info[a].mask for a,u in pred.items())
                            assert all(sha(arr[i])==info[a].member for a,arr in inputs.items())
                            for hi,lo in PAIRS:
                                h,l=ARMS[hi],ARMS[lo]
                                x,y=info[h],info[l]
                                add=pred[h]&~pred[l];lost=pred[l]&~pred[h]
                                nt=nbits(add&truth);nf=nbits(add&~truth);lt=nbits(lost&truth);lf=nbits(lost&~truth)
                                effect=increments(y.tp,x.tp,y.fp,x.fp,r.area,nt,lt,nf,lf)
                                neurons_added=nbits(inputs[h][i]&~inputs[l][i])
                                neurons_lost=nbits(inputs[l][i]&~inputs[h][i])
                                assert neurons_added-neurons_lost==x.selected-y.selected
                                assert abs((x.iou-y.iou)*100-effect['delta_pp'])<1.e-9
                                cells.append(dict(arm=h,baseline=l,mode=r.mode,batch=b,scene=s,panel=r.cluster,size=r.size,
                                    i=i,view=view,part=kitchen(r.name),name=r.name,neurons_added=neurons_added,
                                    neurons_lost=neurons_lost,mask_changed=int(x.mask!=y.mask),new_tp=nt,lost_tp=lt,new_fp=nf,lost_fp=lf,**effect))
    z=pd.DataFrame(cells)
    assert len(z)==1246*len(PAIRS)
    save(z,J,'transition_views.csv')
    cols=list(z.columns[z.columns.get_loc('neurons_added'):])
    control=pd.read_csv(J/'effects.csv')
    control=control[(control.batch=='pooled')&(control.metric=='iou')].set_index(['arm','baseline','mode','subset'])
    aggregate=[]
    for (arm,baseline,mode),p in z.groupby(['arm','baseline','mode']):
        for subset in ('all','large','medium','small','cap','body','extended','original'):
            if subset=='all':q=p
            elif subset in ('large','medium','small'):q=p[p['size']==subset]
            elif subset in ('cap','body'):q=p[p.part==subset]
            else:q=p[p.panel==subset]
            per_point=q.groupby(['scene','batch','i'])[cols].mean()
            per_scene=per_point.groupby(level='scene').mean()
            avg=per_scene.mean()
            assert abs(avg.delta_pp-control.loc[(arm,baseline,mode,subset),'delta_pp'])<1.e-8
            aggregate.append(dict(arm=arm,baseline=baseline,mode=mode,subset=subset,scenes=len(per_scene),points=len(per_point),views=len(q),**avg.to_dict()))
    tab=pd.DataFrame(aggregate)
    save(tab,J,'transitions.csv')
    print('Accurate paired decomposition',len(z),'view pairs in',len(tab),'groups')
if __name__=='__main__':main()

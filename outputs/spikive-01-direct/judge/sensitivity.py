"""Fixed secondary analysis excluding every potentially repeated grid prompt source."""
from analysis import J,pd,np,ARMS,subgroups,grouped,save
def main():
    g=pd.read_csv(J/'grid.csv')
    p=pd.read_csv(J/'points.csv',keep_default_na=False)
    p=p.merge(g,on=['batch','scene','i'],how='left',validate='many_to_one')
    assert p.seed.eq(p.used_seed).all()
    rows=[];effects=[]
    for (overlap,mode),port in p.groupby(['train_grid_seed','mode']):
        branch='overlap'if overlap else'disjoint'
        for tag,q in subgroups(port):
            keys=['arm','scene','physical']
            by=q.groupby(keys)[['iou','precision','recall']].mean()
            counts=q.groupby(keys).size()
            views=q.groupby(keys).views.sum()
            n=int(counts.sum()/len(ARMS))
            if tag=='all':assert n==(36 if overlap else 429)
            total=int(views.sum()/len(ARMS))
            if tag=='all' and mode=='cross':assert total==(62 if overlap else 719)
            ix=by.loc[ARMS[0]].index
            names=tuple(ix.get_level_values('physical'))
            nphysical=len(set(names))
            meta=dict(branch=branch,mode=mode,subset=tag,clicks=n,views=total,scenes=len(ix),sources=nphysical)
            if not overlap and tag=='all':assert nphysical==19 and len(ix)==28
            for a in ARMS:
                assert by.loc[a].index.equals(ix)
                rows.append(dict(**meta,arm=a,**by.loc[a].mean().to_dict()))
            for a in ARMS[:3]:
                delta=(by.loc[ARMS[-1]]-by.loc[a])*100
                vals=np.percentile(grouped(names)@delta.values,[2.5,97.5],axis=0) if nphysical>1 else np.full((2,3),np.nan)
                for i,k in enumerate(delta.columns):
                    d=delta[k]
                    effects.append(dict(**meta,arm=ARMS[-1],baseline=a,metric=k,delta_pp=d.mean(),lo_pp=vals[0,i],hi_pp=vals[1,i],up=(d>1.e-9).sum(),down=(d< -1.e-9).sum(),ties=(d.abs()<=1.e-9).sum()))
    s=pd.DataFrame(rows);e=pd.DataFrame(effects)
    save(s,J,'sensitivity.csv');save(e,J,'sensitivity_effects.csv')
    print(s.query("subset=='all' and mode=='cross'").to_string(index=False))
if __name__=='__main__':main()

"""Assess sealed topology projections with held-out view masks. No fitting."""
from routes import bits,D,pd,np,hashlib
from pathlib import Path
def measure(split,root):
    e=root/'eval'
    refs={}
    for (sc,v),a in pd.read_csv(e/'reference.csv').groupby(['scene','view']):
        with np.load(e/f'references/{sc}_{v}.npz')as f:
            for row in a.itertuples():
                data=f[f'{row.x}_{row.y}'][row.k]
                assert hashlib.sha256(data).hexdigest()==row.sha
                refs[sc,v,row.x,row.y]=bits(data)
    rows=[]
    a=pd.read_csv(e/'clicks.csv.gz').query("method=='U21' and source==0")
    assert len(a)=={'main':1164,'confirm':504}[split]
    for (sc,t),part in a.groupby(['scene','teacher']):
        with np.load(e/f'fields/{sc}_{t}.npz')as f,np.load(D/f'hops/{sc}_{t}_{split}.npz')as h:
            for r in part.itertuples():
                q,v=r.q,r.view
                goal=refs[sc,v,r.tx,r.ty]
                assert r.ref_area>0 and goal.bit_count()==r.ref_area
                area=bits(f[f'coverage_{v}']);valid=bits(f[f'valid_{v}'])
                filled=bits(f[f'contact_U21_{q}_{v}'])
                known=bits(f[f'U21_{q}_{v}'])
                fw=bits(f[f'direct_{q}_{v}']);either=bits(f[f'either_{q}_{v}'])
                two,bi,late=map(bits,h[f'{q}_{v}'])
                assert not(fw&~two or two&~bi or either&~bi or bi&~valid or fw&~late or late&~valid)
                missed=goal&area&~filled;unlinked=missed&valid&~either
                assert missed.bit_count()==r.zero+r.weak
                denom=r.ref_area
                def sh(x):return x.bit_count()/denom
                for method,label in [('direct',fw),('either',either),('two',two),('bi',bi),('fired',late)]:
                    added=label&~filled
                    # Overlay of two thresholded maps is a lower bound for the
                    # image from the union of their 3D carriers, not its render.
                    rows.append(dict(split=split,scene=sc,teacher=t,idx=r.idx,size=r.size,q=q,view=v,
                         arm=method,strict=r.strict,
                         single_uncovered=sh(unlinked),residual=sh(missed),
                         coverage=sh(goal&label),found=sh(missed&label),bridge=sh(unlinked&label),
                         remaining=sh(missed&~label),marginal_fg=(goal&added).bit_count(),
                         marginal_bg=(added&~goal).bit_count(),iou=(goal&label).bit_count()/(goal|label).bit_count(),
                         precision=(goal&label).bit_count()/max(1,label.bit_count()),
                         current_iou=(goal&known).bit_count()/(goal|known).bit_count()))
    return pd.DataFrame(rows)
def reduce(z):
    vals=['coverage','found','bridge','remaining','residual','single_uncovered','precision','iou','current_iou']
    result=[]
    for split,sub in z.groupby('split'):
        for region,a in [('all',sub),*sub.groupby('size')]:
            for t,b in [('all',a),*a.groupby('teacher')]:
                stat=b.groupby(['scene','idx','teacher','q','arm'])[vals].mean()
                for keys in [['scene','idx','teacher','arm'],['scene','idx','arm'],['arm']]:
                    stat=stat.groupby(level=keys).mean()
                assert np.allclose(stat.found+stat.remaining,stat.residual)
                stat['found_fraction']=stat.found/stat.residual
                stat['bridge_fraction']=stat.bridge/stat.single_uncovered
                flow=b.groupby('arm')[['marginal_fg','marginal_bg']].sum()
                result.append(stat.join(flow).reset_index().assign(split=split,group=region,teacher=t))
    return pd.concat(result,ignore_index=True)
if __name__=='__main__':
    q=pd.concat([measure('main',D.parent),measure('confirm',D.parent/'confirm')],ignore_index=True)
    stats=reduce(q)
    for table,name in [(q,'hop_views.csv.gz'),(stats,'hop_summary.csv')]:
        p=D/name
        if p.exists():pd.testing.assert_frame_equal(table,pd.read_csv(p),check_dtype=False)
        else:table.to_csv(p,index=False)
    keys=['split','group','arm','coverage','found','found_fraction','bridge_fraction','marginal_fg','marginal_bg','precision','iou']
    print(stats.query("teacher=='all' and group!='small'")[keys].round(5).to_string(index=False))


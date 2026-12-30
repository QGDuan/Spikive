"""Check actual production event counts and separate net size changes by receiver state."""
from analysis import J,B,RENAME,read,save,ARMS,np,pd
from decompose import PAIRS
def main():
    points=pd.read_csv(J/'points.csv',keep_default_na=False)
    tab=points[points['mode']=='cross']
    orders=pd.read_csv(B/'events.csv')
    orders=orders[orders.arm.isin(RENAME)].copy()
    orders['arm']=orders.arm.map(RENAME)
    assert len(orders)==1395
    rows=[]
    for scene in sorted(tab.scene.unique()):
        info=read(J.parent/'runtime'/f'{scene}.json')
        assert info['scene']==scene
        assert info['n']==read(B/'base'/f'{scene}.json')['n']
        rows.extend(info['rows'])
    df=pd.DataFrame(rows)
    key=['batch','scene','i']
    assert len(df)==len(tab)==465*len(ARMS)
    df=df.merge(tab[key+['arm','physical','size','part','panel','used_seed','member','selected','iou','recall','precision']],on=key+['arm','member','selected'],how='left',validate='one_to_one')
    assert (df.seed==df.used_seed).all()
    checks=key+['sha','member','seed','waves','same','cross','stop','wait','events','touched','recycled','maxGap','invalid','terminal','terminalStop','terminalWait']
    assert set(df.arm)==set(ARMS)
    restored=df[df.arm.isin(RENAME.values())]
    assert len(restored.merge(orders,on=['arm']+checks,validate='one_to_one'))==1395
    print('All 1395 historical orders and event counts preserved')
    for k in ['terminal','terminalStop','terminalWait']:
        if df[k].isna().any():
            assert df.loc[df[k].isna(),'arm'].eq('V0.1-M').all()
            df[k]=df[k].fillna(0).astype(int)
    assert (df.terminal==df.terminalStop+df.terminalWait).all()
    assert (df.selected==1+df.same+df.cross+df.terminal).all()
    assert (df.touched==df.selected-1+df.stop+df.wait).all()
    df['pre_stop']=df.stop+df.terminalStop
    df['pre_wait']=df.wait+df.terminalWait
    cols=['events','touched','same','cross','pre_stop','pre_wait','terminal','terminalStop','terminalWait','stop','wait','selected']
    direct=df[df.arm==ARMS[3]].copy()
    assert direct['first'].between(0,direct.same).all() and direct.terminal.eq(0).all()
    direct['local_same']=direct.same-direct['first']
    direct['local_added']=direct.local_same+direct.cross
    direct['nonseed']=direct.selected-1
    assert (direct['first']+direct.local_added==direct.nonseed).all()
    for scene,v in direct.groupby('scene'):
        assert v.touched.eq(read(B/'base'/f'{scene}.json')['n']-1).all()
    totals=[]
    for group in ['all','large','medium','small','cap','body']:
        rows=direct if group=='all' else direct[direct.part==group] if group in ('cap','body')else direct[direct['size']==group]
        sums=rows[['nonseed','first','local_same','cross','local_added','wait','stop']].sum().astype('int64')
        totals.append(dict(subset=group,clicks=len(rows),added_clicks=int(rows.local_added.gt(0).sum()),cross_clicks=int(rows.cross.gt(0).sum()),**sums.to_dict(),first_share=sums['first']/max(1,sums.nonseed),local_share=sums.local_added/max(1,sums.nonseed)))
    save(pd.DataFrame(totals),J,'direct_phase.csv')
    save(df,J,'events.csv')
    times=[]
    for a in ARMS:
        g=df[df.arm==a]
        rec={'arm':a,'clicks':len(g)}
        for k in ['ms','cpu_ms','propagate_ms','anchor_ms']:
            assert np.isfinite(g[k]).all()
            rec[k+'_p50']=g[k].median()
            rec[k+'_p95']=g[k].quantile(.95)
        times.append(rec)
    save(pd.DataFrame(times),J,'timing.csv')
    totals=[]
    differences=[]
    for sub in ['all','small','medium','large','cap','body','original','extended']:
        tag='size'if sub in ('small','medium','large')else'part'if sub in ('cap','body')else'panel'
        x=df if sub=='all'else df[df[tag]==sub]
        for a,g in x.groupby('arm'):
            c=g[cols].sum().to_dict()
            totals.append(dict(arm=a,subset=sub,clicks=len(g),**c,core_per_touch=(c['same']+c['cross'])/max(c['touched'],1),terminal_per_touch=c['terminal']/max(c['touched'],1)))
        for k,l in PAIRS:
            a,b=ARMS[k],ARMS[l]
            c=x[x.arm==a].set_index(key)[cols]-x[x.arm==b].set_index(key)[cols]
            assert not c.isna().any().any()
            d=c.groupby(level='scene').mean().mean()
            assert abs(d.selected-d.touched+d.pre_stop+d.pre_wait-d.terminal)<1.e-6
            differences.append(dict(arm=a,baseline=b,subset=sub,clicks=len(c),**d.to_dict()))
    save(pd.DataFrame(totals),J,'event_totals.csv')
    save(pd.DataFrame(differences),J,'event_delta.csv')
    print('Event and binding checks passed',len(df),'records')
if __name__=='__main__':main()

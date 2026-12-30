"""Check actual production event counts and separate net size changes by receiver state."""
from analysis import J,read,save,ARMS,np,pd
from decompose import PAIRS
def main():
    points=pd.read_csv(J/'points.csv',keep_default_na=False)
    tab=points[points['mode']=='cross']
    orders=pd.read_csv(J/'orders.csv')
    rows=[]
    for scene in sorted(tab.scene.unique()):
        info=read(J.parent/'runtime'/f'{scene}.json')
        assert info['scene']==scene
        ref=read(J/'base'/f'{scene}.json')
        assert info['base']['xyz']==ref['binding']['xyz']
        assert info['base']['f']==ref['binding']['feature']
        assert info['base']['adj']==ref['binding']['adj']
        arms=info['arms']
        assert set(arms)==set(ARMS)
        u,m,init,direct=[arms[k]for k in ARMS[1:]]
        assert arms['V0.0']['codes']==m['codes']==ref['binding']['codes']
        assert arms['V0.0']['W']==ref['binding']['W']
        assert u['codes']==init['codes']==direct['codes']!=m['codes']
        for a in ('U','M','C'):
            f=read(J.parent/'fit'/a/f'{scene}.json')
            base=arms['V0.0']if a=='M'else init
            r={'U':u,'M':m,'C':direct}[a]
            assert f['codes']==base['codes']==r['codes'] and f['W0']==base['W'] and f['W']==r['W']
            assert f['wfeature_sha']==info['base']['f']
            assert f['read14']==info['base']['read14'] and f['ref']==info['base']['weights']
            assert (a=='U')==(f['labels'] is None)
        rows.extend(info['rows'])
    df=pd.DataFrame(rows)
    key=['batch','scene','i']
    assert len(df)==len(tab)==465*len(ARMS)
    df=df.merge(tab[key+['arm','physical','size','part','panel','used_seed','member','selected','iou','recall','precision']],on=key+['arm','member','selected'],how='left',validate='one_to_one')
    assert (df.seed==df.used_seed).all()
    checks=key+['sha','member','seed','waves','same','cross','stop','wait','events','touched','recycled','maxGap','invalid','terminal','terminalStop','terminalWait']
    assert len(df[df.arm=='V0.0'].merge(orders,on=checks,validate='one_to_one'))==465
    assert (df.terminal==df.terminalStop+df.terminalWait).all()
    assert (df.selected==1+df.same+df.cross+df.terminal).all()
    assert (df.touched==df.selected-1+df.stop+df.wait).all()
    df['pre_stop']=df.stop+df.terminalStop
    df['pre_wait']=df.wait+df.terminalWait
    cols=['events','touched','same','cross','pre_stop','pre_wait','terminal','terminalStop','terminalWait','stop','wait','selected']
    save(df,J,'events.csv')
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

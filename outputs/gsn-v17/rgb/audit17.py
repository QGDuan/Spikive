"""Independent mean reconstruction, lineage uniqueness, paired environment sensitivity."""
from pack import *
from statistics import mean
M=BASE/'metrics'
def audit():
    stages=['U14','D15','U16','Xjoint','Joint16','C17','N17','R17']
    fields=['psnr','ssim','mae','edge_mae']
    table=read(M/'views.csv')
    observations={(r['scene'],r['teacher'],r['stage'],r['view']):r for r in table}
    assert len(observations)==len(table)==8*43*4
    fits=[meta(BASE/'models'/job(s,t))for s in SCENES for t in FIELDS]
    for name in ['source','feature_sha','joint_sha','payload_sha']:
        assert len(set(x[name] for x in fits))==32
    for s in SCENES:
        cams=cameras(s)
        assert set(cams[2]).isdisjoint(cams[3])
        for t in FIELDS:
            for v in map(str,cams[3]):
                rs=[observations[s,t,a,v]for a in stages if a not in ('U14','D15','Xjoint')]
                for k in ['points','coverage','alpha']: assert len(set(float(r[k])for r in rs))==1
    old={(r['scene'],r['stage']):r for r in read(OLD/'render/metrics/scenes.csv')}
    e={(r['scene'],r['stage']):r for r in read(OLD/'joint/full-matched.csv')if r['split']=='hold'}
    sm={(r['scene'],r['stage']):r for r in read(M/'summary.csv')}
    errs=[]
    for k in fields:
        for a in stages:
            vals=[]
            for s in SCENES:
                m=mean(float(r[k])for r in table if r['stage']==a and r['scene']==s)
                errs.append(abs(m-float(sm[s,a][k])))
                if(s,a)in e:errs.append(abs(m-float(e[s,a][k])))
                if(s,a)in old:errs.append(abs(m-float(old[s,a]['hold_'+k])))
                vals.append(m)
            errs.append(abs(mean(vals)-float(sm['mean',a][k])))
    assert max(errs)<1e-12,max(errs)
    report=[]
    groups=[[s]for s in SCENES if s not in ('room','lounge')]+[['room','lounge']]
    idx=np.random.default_rng(17732).integers(7,size=(30000,7))
    for a in stages[:-1]:
        for k in fields:
            d=np.array([mean(float(sm[s,'R17'][k])-float(sm[s,a][k])for s in g)for g in groups])
            ci=np.quantile(d[idx].mean(1),[.025,.975])
            report.append(dict(reference=a,metric=k,mean_seven_environments=d.mean(),ci_low=ci[0],ci_high=ci[1],
                          exclude_both_room_and_lounge=d[:-1].mean()))
    dump(M/'environments.csv',report)
    print('max archived mean discrepancy',max(errs),'distinct frozen fields',len(fits),'unique measurements',len(observations))
if __name__=='__main__':audit()

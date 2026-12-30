"""Observable-only, frozen-prefix diagnostics. No model changes, no judge data or rendered output."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_data = _sp_os.getenv('SPIKIVE_DATA', _sp_root + '/data')
import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
root=Path(__file__).resolve().parent
M=root.parent
V=M.parent/'spikive-v33'
D=Path((_sp_data + '/spikive-v33m'))
dest=Path(os.getenv('V33M_POTENTIAL_OUT',root))
def guard(event,args):
    if event=='open' and isinstance(args[0],str)and any(p in args[0]for p in ('/judge/','/timejudge/','/references/','/predictions/','/test/','/masked-main/','/clock/blind/')):
        raise PermissionError(args[0])
sys.addaudithook(guard)
def read(f):return json.loads(f.read_text())
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()
def save(name,rows):
    with (dest/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def avg(rows,group):
    rec={}
    for row in rows:
        key=tuple(row[k]for k in group)
        rec.setdefault(key,[]).append(row)
    return [dict(zip(group,key),n_scenes=len(val),**{k:float(np.mean([r[k]for r in val])) for k in rows[0] if k not in ('scene',*group)}) for key,val in rec.items()]
arms=('V33','V33M','V33Top','V33D')
levels=('part','middle','whole')
indices=(0,3,2)
names=('const','pair','context','repeat','scale','surface','neighbour','launch','local','history','charge')
def auc(y,x):
    # Continuous (soft-vote) AUC: every valid observation carries mass y and 1-y.
    # Exact ties, including the same observation on both sides, receive half credit.
    p=y.sum();q=y.size-p
    if p<=0 or q<=0:return np.nan
    return float((y@rankdata(x)-p*(p+1)/2)/(p*q))
def vals(z):
    return np.percentile(z,[10,50,90])
def distribution(z):
    p=vals(z)
    return dict(mean=z.mean(),std=z.std(),p10=p[0],median=p[1],p90=p[2],nonnegative=(z>=0).mean())
def rates(z,y):
    # Flatten over past inputs only. No layer-permission/first-fire constraints.
    pos=y.sum();neg=(1-y).sum()
    assert pos>0 and neg>0
    return np.array([(z<0)@y/pos,(z>=0)@(1-y)/neg,(np.logaddexp(0,z)-y*z).mean()])
def component(m,r):
    coef=m['edge']*r['syn']+m['crossW']*r['wrep']
    w=(r['kernel']*expit(coef)).sum(1)
    charges=w*expit(m['emit']*r['src'])*np.power(m['rho'],r['age'])
    return np.add.reduceat(charges,np.cumsum(r['num'])-r['num'])
def currents(m,r):
    assert m['angle']=='radius' and m['law']=='negative'
    assert min(m[k]for k in ('G','inhibit','adapt','fine_local','fine_adapt'))>=0
    n=len(r['num'])
    base=[np.full(n,m['b']),m['pair']*(r['x']-r['c']),m['context']*r['z'],
          m['crossB']*r['cross'],m['span']*r['angles'][:,1],m['surface']*np.minimum(0.,r['surface']),
          m['neighbors']*r['near'],m['launch']*r['launch']]
    B0=sum(base[:7])
    mass=component(m,r);G=m['G']
    charge=G*mass/(1+mass)
    out={}
    for j,level in enumerate(levels):
        penalty=-(m['inhibit']*(j<2)+m['fine_local']*(j==0))*r['debt']
        adaptation=-(m['adapt']*(j<2)+m['fine_adapt']*(j==0))*r['delay']
        B=B0+penalty
        threshold=B+base[-1]+adaptation
        potential=threshold+charge
        ub=B+G+np.maximum(base[-1],0.)
        limit=threshold+G
        assert np.min(ub-limit)>-1e-10 and np.min(limit-potential)>-1e-10
        assert np.all(mass>=0) and np.isfinite(potential).all()
        fields=dict(zip(names,base+[penalty,adaptation,charge]))
        out[level]=dict(**fields,B0=B0,B=B,threshold=threshold,voltage=potential,mass=mass,static=ub,upper=limit,
                   sensitivity=G/(1+mass)**2)
    return out
def process(s):
    base=read(V/f'learn/models/{s}.json')
    metadata=read(M/f'qa/reproduce/{s}.json');labels=read(M/f'labels/{s}.json')
    trial=read(M/f'models/{s}.json');direct=read(M/f'direct/{s}.json')
    f=M/f'runtime/{s}.json';runtime=read(f)
    assert runtime['source']==trial['source']==direct['source']==base['source']
    assert runtime['source']['token']==metadata['token']==labels['token']
    assert runtime['models']==dict(trial['models'],**direct['models'])
    assert runtime['models']['V33']==base['models']['V33']
    c=D/f'prefix/{s}.npz';a=D/f'labels/{s}.npz'
    assert digest(c)==metadata['digest']==trial['sample']['prefix']
    assert digest(a)==labels['labels']==trial['sample']['labels']
    with np.load(c,allow_pickle=False)as z:
        r={k:z[k]for k in z.files}
    src,idx=r['source_index'],r['idx']
    with np.load(a,allow_pickle=False)as z:
        ids=z['seeds'];den=z['den'][src,idx]
        yes=z['yes'][src,:,idx]
    assert len(ids)==32 and ids.tolist()==[item['seed']for item in base['trace']['starts']]
    assert (idx!=ids[src]).all() and (yes<=den[:,None]).all()
    mask=den>0
    y=yes[mask]/den[mask,None]
    assert np.allclose(y.mean(0),trial['sample']['positive'])
    assert (r['num']>0).all() and r['num'].sum()==len(r['src'])
    assert (r['launch']==(r['clock']==1)).all()
    assert metadata['rows']==len(src) and metadata['mismatch']==0
    seen=np.unique(src[mask])
    anchor=[src[mask]==j for j in seen]
    bind=dict(scene=s,n=len(mask),valid=int(mask.sum()),votes=int(den.sum()),starts=len(ids),present=len(seen),
              edges=int(r['num'].sum()),positive=float(y[:,3].mean()),
              tied=int((y[:,3]==.5).sum()),ambiguous=int(((y[:,3]>0)&(y[:,3]<1)).sum()),
              prefix=metadata['digest'],labels=labels['labels'],runtime=digest(f))
    ana=[];term=[];swaps=[];checks=[];params=[]
    all_fields={}
    for key in arms:
        m=runtime['models'][key]
        full=currents(m,r)
        rec=base['fit']['V33'] if key=='V33' else direct['fit'] if key=='V33D' else trial['fit'][key]
        whole=full['whole']['voltage']
        assert abs((whole>=0).mean()-rec['active'])<1.e-12
        u=np.stack([full[lev]['voltage'][mask] for lev in levels],1)
        truth=y[:,[3,3,3] if key=='V33Top' else indices]
        picked_ce=float((np.logaddexp(0,u)-truth*u).mean())
        if key in ('V33M','V33Top'):
            assert abs(picked_ce-rec['mask']['final']['loss'])<1.e-9
        checks.append(dict(scene=s,model=key,active=float((whole>=0).mean()),stored_active=rec['active'],ce_three=picked_ce,
                            ce_stored=rec['mask']['final']['loss'] if key in ('V33M','V33Top') else ''))
        all_fields[key]={k:{name:a[mask]for name,a in obj.items()}for k,obj in full.items()}
        params.append(dict(scene=s,model=key,**{k:v for k,v in m.items() if k not in ('law','angle')}))
        for j,level in enumerate(levels):
            v=all_fields[key][level]
            for channel in ('matched','top') if j!=1 else ('top',):
                target=y[:,3 if channel=='top' else indices[j]]
                if target.sum()==0 or target.sum()==len(target):raise ValueError((s,j,channel))
                b=v['threshold'];f=v['voltage']
                fn,fp,ce=rates(f,target)
                stop=f<0;reject=(v['upper']<=0)&stop
                impossible=(v['static']<0)&stop
                assert np.all(~impossible|reject)
                terms=[impossible,reject&~impossible,stop&~reject]
                contrib=np.array([t@target/target.sum()for t in terms])
                assert abs(contrib.sum()-fn)<1e-10
                early=((b>=0)&(f>=0))@(1-target)/(1-target).sum()
                assert early<=fp+1e-10
                item=dict(scene=s,model=key,level=level,target=channel,
                     fn=fn,fp=fp,bce=ce,positive=target.mean(),fire=(f>=0).mean(),
                     static_fn=contrib[0],history_fn=contrib[1],charge_fn=contrib[2],bias_fp=early,charge_fp=fp-early,
                     static_all=(v['static']<0).mean(),fixed_cap_all=reject.mean(),threshold_all=(b>=0).mean(),
                     B0_plus_G_below=(v['B0']+m['G']<0).mean(),B_plus_G_below=(v['B']+m['G']<0).mean(),
                     near_cut=(np.abs(f)<.05).mean(),slope_p50=np.median(v['sensitivity']))
                for name in ('B0','B','threshold','mass','charge','voltage'):
                    item['auc_'+name]=auc(target,v[name])
                # Compare same prompt, subject to both positive and negative mass in this sample.
                if level=='middle':
                    for name in ('B0','threshold','charge','voltage'):
                        scores=np.array([auc(target[k],v[name][k])for k in anchor])
                        item['within_'+name]=float(np.nanmean(scores));item['eligible_sources']=int(np.isfinite(scores).sum())
                ana.append(item)
            for name,z in v.items():
                term.append(dict(scene=s,model=key,level=level,component=name,**distribution(z),
                    pos=np.average(z,weights=y[:,3]),neg=np.average(z,weights=1.-y[:,3]),auc=auc(y[:,3],z)))
    for level in levels:
        a=all_fields['V33'][level];target=y[:,3]
        for key in arms[1:]:
            b=all_fields[key][level]
            q0=a['threshold'];q1=b['threshold']
            um=runtime['models']['V33'];mm=runtime['models'][key]
            entries=[]
            # Three separable counterfactual groups. Full Shapley sums exactly to the actual change.
            by={}
            for k in range(8):
                q=[q0,q1][k&1];mass=[a['mass'],b['mass']][(k>>1)&1];gain=[um['G'],mm['G']][k>>2]
                by[k]=rates(q+gain*mass/(1+mass),target)
            for k in [1,2,4]:
                v=sum((by[t+k]-by[t])*(1/6 if t in (1,2,4) else 1/3) for t in range(8) if t&k==0)
                entries.append(v)
            assert np.allclose(sum(entries),by[7]-by[0],atol=1e-12)
            for name,w in zip(('original','new','delta','B_all','mass','gain','new_B_only','new_charge_only'),
                              [by[0],by[7],by[7]-by[0],*entries,by[1],by[6]]):
                swaps.append(dict(scene=s,model=key,level=level,swap=name,fn=w[0],fp=w[1],bce=w[2]))
    return bind,ana,term,swaps,checks,params
if __name__=='__main__':
    outs=[[] for _ in range(6)]
    scenes=sorted(p.stem for p in (M/'runtime').glob('*.json'))
    assert len(scenes)==28
    for s in scenes:
        results=process(s)
        outs[0].append(results[0])
        for category,items in zip(outs[1:],results[1:]):category.extend(items)
        print(s,results[0]['valid'],flush=True)
    for key,d,group in zip(('scope','signals','decomposition','sensitivity','check','coefficients'),outs,
                             (None,('model','level','target'),('model','level','component'),('model','level','swap'),None,('model',))):
        if key=='signals':
            for r in d:
                for field in ['eligible_sources','within_B0','within_threshold','within_charge','within_voltage']:
                    if field not in r:r[field]=-1.
        save(key+'.csv',d)
        if group:
            macro=avg(d,group)
            if key=='signals':
                for r in macro:
                    if r['level']!='middle':
                        for field in ['eligible_sources','within_B0','within_threshold','within_charge','within_voltage']:r[field]=''
                for r in d:
                    if r['level']!='middle':
                        for field in ['eligible_sources','within_B0','within_threshold','within_charge','within_voltage']:r[field]=''
                save(key+'.csv',d)
            assert all(x['n_scenes']==28 for x in macro)
            save(key+'-macro.csv',macro)


"""Stimulus-response covariance. Interactions use raw native tokens, never decoded masks or predicted regions."""
from spread import *
def rawmatch(e,v):
    # All possible unprompted stimuli in one calibrated exposure. This is a matrix of scalar contacts.
    d=t.cdist(e.token[v:v+4096],e.token[v:v+4096]).square()
    g=e.diag[v:v+4096]
    return ((g[:,None]+g[None,:]-d)*.5/(g[:,None]*g[None,:]).sqrt()).clamp(-1,1)
def allcontacts(e,seeds):
    # Compare the continuous response to a reference population. No thresholds or labels.
    ids=e.obs[t.as_tensor(seeds,device='cuda')]
    ans={k:[]for k in ['Direct','Cov','Coop','Elec','CovQ','Volt','Deplete']}
    for k in range(15):
        ix=ids[:,k]-4096*k
        a=rawmatch(e,k*4096)
        # Multiple continuous response laws, with the same presynaptic encoder values.
        ans['Direct'].append(a[ix.clamp_min(0)])
        for key,y in [('Cov',a),('Coop',a.relu().square()),('Elec',a.relu().pow(4)),('CovQ',a.pow(3)),('Volt',t.exp(8*(a-1)))]:
            # Covariance of scalar evidence, not an update to the descriptors.
            p=unit(y-y.mean(1,keepdim=True))
            ans[key].append(p[ix.clamp_min(0)]@p.T)
        # Feed-forward surround depletion in the scalar response across references.
        r=a.mean(1);s=a.std(1).clamp_min(1e-5)
        ans['Deplete'].append(((a[ix.clamp_min(0)]-.5*(r[ix.clamp_min(0),None]+r))*.16/(.5*(s[ix.clamp_min(0),None]+s))).clamp(-1,1))
    return {k:t.cat(v,1)for k,v in ans.items()}
def collect(e,a,bank,q,seed):
    ix=e.obs.long();ix=ix.clamp_min(0)
    use=(e.obs>=0)&(e.obs[seed]>=0);cnt=use.sum(1)
    valid=cnt>0;den=cnt.clamp_min(1);z={}
    for key,tab in bank.items():
        y=tab[q][ix]*use
        z[key]=t.where(valid,y.sum(1)/den,a)
        if key=='Direct':
            scatter=y.square().sum(1)/den-z[key].square()
            z['Spread']=scatter.clamp_min(0).sqrt()
            z['Lo']=t.where(valid,(y+(~use)*2.).min(1).values,a)
            z['Hi']=t.where(valid,(y-(~use)*2.).max(1).values,a)
            z['Consensus']=t.where(valid,(y.relu().square().sum(1)/den).sqrt(),a)
    assert float((z['Direct']-a).abs().max())<.0002
    return z
def run(s):
    e=Contrast(s,'V43');m=read(L/f'metrics/covfit/{s}_V43.json')
    v=m['fit']['parameters'];b,pp,f,g,rho,w,h=[v[k]for k in names]
    i,mean,raw,wide,dst,weight,null,sd=response(e,m)
    seeds=read(L/'seeds.json')[s];rows=[];outs={}
    bank=allcontacts(e,seeds)
    for q,seed in enumerate(seeds):
        a,ms=prompt(e,i,seed)
        c=.5*(wide+wide[seed]);r=.5*(c+null+sd)
        z=collect(e,a,bank,q,seed)
        candidates={'Reg':a,'Lo':a-.5*z['Spread'],'Hi':a+.5*z['Spread'],'Consensus':z['Consensus']}
        for key in ['Cov','Coop','Elec','CovQ','Volt','Deplete']:candidates[key]=z[key]
        for key,val in candidates.items():
            for tone,similarity in [('Full',val),('Mix',.5*(val+a))]:
                if tone=='Mix'and key in ['Reg','Lo','Hi','Consensus']:continue
                arm=key+tone;B=b+pp*(similarity-r)+f*similarity;B[e.f==0]=-1000
                out,st=replay(seed,dst,16,weight,cpu(B),cpu(t.sigmoid(h*similarity)),g,rho)
                rows.append(dict(scene=s,q=q,method=arm,seed=seed,size=int(out.sum()),**st))
                outs.setdefault(arm,[]).append(np.packbits(out))
    d={k:np.stack(v)for k,v in outs.items()}
    with np.load(L/f'spread/{s}.npz')as f:assert np.array_equal(d['RegFull'],f['Reg'])
    (L/'response').mkdir(exist_ok=True)
    np.savez_compressed(L/f'response/{s}.npz',**d)
    save(L/f'metrics/responseSpikes/{s}.json',rows)
    print(s,len(outs),flush=True)
if __name__=='__main__':
    t.cuda.set_per_process_memory_fraction(.25)
    with t.inference_mode():
        for s in SCENES:run(s);t.cuda.empty_cache()

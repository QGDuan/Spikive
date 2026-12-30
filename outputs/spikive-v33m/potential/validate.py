"""Independent numerical and accounting checks of the fixed traces, including D's extra edge terms."""
from recompute import *
def csvrows(name):
    with (dest/name).open()as f:return list(csv.DictReader(f))
def main():
    scope=csvrows('scope.csv');check=csvrows('check.csv')
    expected=dict(starts=896,n=286076,edges=833973,valid=276604,present=896,votes=2032018,tied=14587,ambiguous=144075)
    for key,val in expected.items():assert int(sum(float(r[key])for r in scope))==val
    assert len(check)==112 and len(scope)==28
    side=[];errors=[]
    for row in check:
        assert abs(float(row['stored_active'])-float(row['active']))<1e-12
        s=row['scene'];k=row['model'];rec=read(M/f'direct/{s}.json')
        if k in ('V33Top','V33M'):
            errors.append(abs(float(row['ce_three'])-float(row['ce_stored'])))
        if k!='V33D':continue
        pp=D/f'labels/edge/{s}.npz';assert digest(pp)==rec['inputs']
        m=rec['models']['V33D']
        with np.load(D/f'prefix/{s}.npz',allow_pickle=False)as z:
            w=m['edge']*z['syn']+m['crossW']*z['wrep'];a=m['emit']*z['src']
            both=z['both'];vis=z['vis']
        with np.load(pp,allow_pickle=False)as p:
            cw=(p['union']>0)&both;ca=(p['den']>0)&vis
            wy=p['inter'][cw]/p['union'][cw];ay=p['yes'][ca]/p['den'][ca]
        assert [int(cw.sum()),int(ca.sum())]==rec['usable']
        wt=w[cw];at=a[ca]
        edge=np.mean(np.logaddexp(0,wt)-wt*wy)
        amp=np.mean(np.logaddexp(0,at)-at*ay)
        full=float(row['ce_three'])+edge+amp;stored=rec['fit']['mask']['final']['loss']
        errors.append(abs(full-stored));side.append(dict(scene=s,edge=edge,release=amp,three=float(row['ce_three']),total=full,stored=stored))
    assert len(errors)==84 and max(errors)<1.e-10
    save('direct-contact.csv',side)
    # Direct enumeration verifies rank AUC with both ties and fractional votes.
    probe=np.array([0.,.2,.5,.5,.7,1.]);x=np.array([.5,.5,-1.,-1.,.7,.7]);z=probe[:,None]*(1-probe[None,:])
    brute=np.sum(z*((x[:,None]>x[None,:])+.5*(x[:,None]==x[None,:])))/np.sum(z)
    assert abs(brute-auc(probe,x))<1e-14
    cells=csvrows('signals.csv')
    assert len(cells)==560
    for row in cells:
        assert abs(sum(float(row[f])for f in ('static_fn','history_fn','charge_fn'))-float(row['fn']))<1.e-12
        assert abs(sum(float(row[f])for f in ('bias_fp','charge_fp'))-float(row['fp']))<1.e-12
    delta={}
    for key in ('fn','fp','bce','auc_voltage','within_voltage','auc_threshold','within_threshold'):
        q={(r['scene'],r['model']):float(r[key]) for r in cells if r['level']=='middle'}
        d=np.array([q[r['scene'],'V33M']-q[r['scene'],'V33']for r in scope])
        delta[key]=dict(positive=int((d>0).sum()),negative=int((d<0).sum()),mean=float(d.mean()))
    out=dict(source=expected,n_check=len(check),aux_loss_count=len(errors),max_error=max(errors),middle_M_minus_U=delta)
    (dest/'validation.json').write_text(json.dumps(out,indent=1)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()


"""Identifiability of the actual 15-view training design before ridge regularization.
Use the frozen and hashed design prefix from joint.py; never refit or touch a model file.
"""
from joint import *
import inspect
out=N/'theory'
def evidence():
    # Exact float32 inputs to the solver. Accumulate moments for diagnostics in float64.
    text=inspect.getsource(fit)
    assert sha((N/'code/joint.py').read_bytes())==meta(N/'metrics/lock')['sha']['code/joint.py']
    text=text.split('    # Target =')[0].replace('def fit(', 'def design(')
    text=text.replace('    src=RAM/', '''    n=n.double();sx=sx.double();sxx=sxx.double()
    lo=torch.ones_like(p);hi=torch.zeros_like(p);count=torch.zeros_like(p)
    src=RAM/''').replace('            n+=measure;', '''            count+=(measure>0)
            lo=torch.where(measure>0,torch.minimum(x,lo),lo)
            hi=torch.where(measure>0,torch.maximum(x,hi),hi)
            x=x.double()
            n+=measure;''')
    text+='    return p,n,sx,sxx,ok,cs.double(),m.double(),lo,hi,count\n'
    assert text.count('return ')==1
    scope=globals().copy();exec(text,scope)
    return scope['design']
def analyze(sc,t,design):
    p,n,sx,sxx,ok,c,m,lo,hi,count=design(sc,t)
    denom=n*sxx
    # Ratio of determinants after unit column normalization, zero for rank-one pairs.
    eta=torch.where((denom>0)&(lo<hi),1-sx.square()/denom.clamp_min(1.e-40),0.).clamp(0,1)
    # Remove the slope nuisance parameter analytically. If x vanishes, it cannot
    # inform the slope but the full intercept information remains.
    h=torch.where(sxx>0,n*eta,n)
    weights=m[:,None]*ok
    g=(weights*h).sum(0);v=(weights*h*c).sum(0);w=(weights*h*c*c).sum(0)
    det=(g*w-v.square()).clamp_min(0)
    supported=ok.any(0)
    identifiable=(det>64*torch.finfo(det.dtype).eps*g*w)&supported
    eta0=eta[ok]
    a0=det[identifiable]/(g[identifiable]*w[identifiable])
    info_ratio=(weights*h).sum()/(weights*n).sum()
    rec=dict(scene=sc,teacher=t,pairs=int(ok.sum()),one=int(((count==1)&ok).sum()),
        no_signal=int(((sxx==0)&ok).sum()),flat_nonzero=int(((lo==hi)&(sxx>0)&ok).sum()),
        variable=int(((lo<hi)&ok).sum()),receivers=int(supported.sum()),full_receiver=int(identifiable.sum()),
        total_intercept_factor=float(info_ratio))
    assert rec['pairs']==rec['variable']+rec['no_signal']+rec['flat_nonzero']
    for key,y in [('pair',eta0),('conditional',a0)]:
        for q in [10,50,90]:
            rec[key+str(q)]=float(torch.quantile(y,q/100.))
    return rec
if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    design=evidence();rows=[]
    with torch.inference_mode():
        for s in SCENES:
            for t in FIELDS:
                rows.append(analyze(s,t,design));print(s,t,rows[-1]['pair50'],flush=True)
    dump(out/'rank.csv',rows)
    for k in list(rows[0])[2:]:
        a=np.array([r[k]for r in rows])
        print(k,a.sum() if a.dtype.kind=='i' else np.quantile(a,[0,.5,1]))

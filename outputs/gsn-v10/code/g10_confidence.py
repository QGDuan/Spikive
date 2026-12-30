"""Read own candidate likelihoods for the same evaluation clicks. No labels or propagation."""
from g10 import *
from g10_anchor import Calibrated
import inspect,textwrap
code=textwrap.dedent(inspect.getsource(Calibrated.fast))
code=code.replace("alpha=np.exp(np.minimum(0,ll-np.logaddexp(denom,null)))","return ratio, gap, w, mass, np.exp(ll-top0), area")
exec(code,globals())
for sc in sys.argv[1:]:
    for t in T[:2]:
        z=load(sc,t,'local')
        seeds=get_seeds(sc,t)
        z.prompts=Calibrated(z,'A')
        r,gap,weight,mass,odds,area=fast(z.prompts,seeds)
        for i,q in enumerate(ev.tasks(sc)):
            if q['direction']!='A' or q['click']:continue
            arg=odds[i].argmax()
            st=' '.join(f"{odds[i,j]:.3g}×{weight[i,j]:.2f}@{mass[i,j]:.0f}" for j in np.argsort(-odds[i])if weight[i,j]>.05)
            print(sc,t,q['idx'],round(r[i],3),round(gap[i,0],3),round((weight[i]*odds[i]).sum()/max(1.e-6,weight[i,arg])-1,3),st,flush=True)

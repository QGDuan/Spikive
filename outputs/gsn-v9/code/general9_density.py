from general9_anchor import *
for sc in sys.argv[1:]:
    t='sam2';z=load(sc,t,'fixed')
    q=ev.tasks(sc)
    seeds=get_seeds(sc,t)
    labels,alpha=z.prompts(seeds)
    _,direct=Anchor9(z,'D')(seeds)
    mass=z.f.mass[z.f.offset[None,:]+labels]
    for k,r in enumerate(q):
        if r['click'] or r['direction']!='A':continue
        x=alpha[k];y=direct[k];m=mass[k]
        print(sc,k,[f'{x[i]:.2f}/{y[i]:.2f}@{m[i]:.0f}'for i in np.argsort(-x)if y[i]>.001],flush=True)

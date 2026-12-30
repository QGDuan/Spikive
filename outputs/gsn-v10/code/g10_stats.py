from g10 import *
def analyze(sc,t,kind):
    z=load(sc,t,kind);s=z.f
    seeds=get_seeds(sc,t)
    labels,alpha=z.prompts(seeds)
    print(sc,t,kind,flush=True)
    for i,r in enumerate(ev.tasks(sc)):
        if r['direction']!='A'or r['click']!=0:continue
        seed=seeds[i]
        m=s.mass[s.offset+labels[i]]
        vis=s.c[:,seed]/255.
        stats=' '.join(f'{alpha[i,j]:.2f}/{vis[j]:.1f}@{int(m[j])}'for j in np.argsort(-alpha[i])if vis[j]>.05)
        print(r['idx'],seed,stats,flush=True)
    z.prompts=None;del z;gc.collect()
if __name__=='__main__':
    for s in sys.argv[1:]:
        for t in T:
            for kind in (('native',)if t in ('sam1','sam2')else ('native','compact','repeat')):
                analyze(s,t,kind)

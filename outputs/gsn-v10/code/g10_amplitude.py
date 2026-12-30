"""Matched interventions on one unchanged field, held-out stop and candidate hierarchy."""
from g10_predict import *
from g10_sh import variants,set_graph
def alternatives(sc,kind):
    for t in T:
        branch='local' if t in ('sam1','sam2') else kind
        z=load(sc,t,branch)
        z.params['joint']=model(branch,t,sc,False)
        seeds=get_seeds(sc,t)
        shapes=variants(sc,z)
        amp=variants(sc,z,True)
        for tags,vals in [(('A',),shapes),(('B','AB'),amp)]:
            g,_,r=vals
            set_graph(z,g,r)
            for tag in tags:
                z.prompts=Calibrated(z,'A')if 'A'in tag else fast8.Anchor(z,neutral(),True)
                seq=benchmark(z,t,seeds,tag,mode=13)
                print(sc,t,tag,len(seq),sum(map(len,seq)),flush=True)
        z.prompts=None
        del z,shapes,amp;gc.collect()
if __name__=='__main__':
    for sc in sys.argv[2:]:alternatives(sc,sys.argv[1])

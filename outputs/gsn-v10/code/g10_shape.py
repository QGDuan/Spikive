"""Evaluate spherical kernel on actual pulsed edges, sharing all neural weights."""
from g10_predict import *
from g10_sh import variants,set_graph
def run_sc(kind,sc):
    for t in T:
        z=load(sc,t,kind)
        seeds=get_seeds(sc,t)
        z.params['joint']=model(kind,t,sc,False)
        graph,relay,local=variants(sc,z)
        for name,edges in [('H',relay),('S',local)]:
            set_graph(z,graph,edges)
            seq=benchmark(z,t,seeds,name,mode=13)
            print(sc,t,name,sum(map(len,seq)),flush=True)
        z.prompts=None
        del z,graph,relay,local
        gc.collect()
if __name__=='__main__':run_sc(*sys.argv[1:])

"""Training traces for identifiability of the two inhibition terms. Frozen probes, no labels."""
from check33 import *
from fit33 import Circuit,apertures,scene,traces,probe,A,H
@t.no_grad()
def process(s):
    source=read(V/f'explore/models/{s}.json')
    e=scene(s);assert e.lock==source['source']
    R=apertures(e);a=Circuit(e,R,A);b=Circuit(e,R,H)
    obs,log=traces(e,a,b,probe(a));assert log==source['trace']
    # Restore only recorded continuous stimuli. Do not retain old firing labels.
    data={k:cpu(x)for k,x in obs.items()if k!='fired'}
    data['probe_seed']=np.repeat([i['seed']for i in log['starts']],[i['taken']for i in log['starts']])
    folder=T/'work/traces';folder.mkdir(exist_ok=True)
    np.savez(folder/f'{s}.npz',**data)
    assert sha(cpu(e.token))==e.lock['token']
    print(s,log['rows'],log['edges'],t.cuda.max_memory_reserved()//2**20,flush=True)
if __name__=='__main__':
    setup()
    for s in ('d_kitchen',*sorted(set(all_scenes)-{'d_kitchen'})):
        if not(T/f'work/traces/{s}.npz').exists():process(s)
        t.cuda.empty_cache()


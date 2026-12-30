"""Run a single independent teacher at a time. No mask, class or reference-set routing."""
from g10 import *
import g10_evidence as evidence
import reliability8 as rel
from g10_anchor import Calibrated
def model(kind,t,sc,pooled):
    hold='pooled'if pooled else ENV[sc]
    src=W/kind/t/hold
    wait(src/'reliability.json')
    a=json.loads((src/'stop.json').read_text())
    b=json.loads((src/'reliability.json').read_text())
    assert all(m['teacher']==t and m['kind']==kind and m['held']==hold for m in (a,b))
    assert set(a['train'])==set(b['train'])==set(s for s in SC if ENV[s]!=hold)
    x=np.fromfile(src/'stop.bin','<f4')
    y=np.fromfile(src/'reliability.bin','<f4')
    assert x.size==y.size==417 and sha(x)==a['sha256']==b['stop'] and sha(y)==b['sha256']
    return np.concatenate((x,y))

def run(kind,sc,tags):
    for t in T:
        actual=kind
        if kind in ('compact','repeat','boundary','contour') and t in ('sam1','sam2'):
            actual='native'
        if kind in ('locrep','flow','locedge','dualtree','locbias') and t in ('sam1','sam2'):
            actual='local'
        z=load(sc,t,actual)
        proof=json.loads((W/f'proof/{sc}_{t}_{actual}_edges.json').read_text())
        assert all(proof[k]==v for k,v in z.meta.items())
        seeds=get_seeds(sc,t,os.environ.get('GSN10_SOURCE','fixed'))
        if tags[0].startswith(('X','G','L','O','Q','U','Z','T','E','J','N','CA')):
            from g10_sh import variants,set_graph
            graph,_,relay=variants(sc,z);set_graph(z,graph,relay)
        for tag in tags:
            z.params['joint']=model(actual,t,sc,tag.startswith('P') or tag.startswith('XP'))
            z.prompts=Calibrated(z,tag) if tag in ('D','Y','M','T','CA') else fast8.Anchor(z,neutral(),True)
            mode=13
            if tag.endswith('C'):mode=1
            if tag.endswith('R'):mode=11
            if tag.endswith('V'):mode=0
            if mode==13:evidence.bind(z)
            else:rel.bind(z)
            seq=benchmark(z,t,seeds,tag,mode=mode)
            assert z.prompts.retries==0
            print(sc,t,tag,len(seq),sum(map(len,seq)),flush=True)
        z.prompts=None;del z;gc.collect()
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])

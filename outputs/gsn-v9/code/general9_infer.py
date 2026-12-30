"""Ablate fold-specific and pooled stop heads with identical frozen inputs."""
from general9 import *
from general9_anchor import Anchor9

def decode(kind,tags,sc):
    z=None
    for t in T:
        z=load(sc,t,kind,z)
        seeds=get_seeds(sc,t,kind)
        for tag in tags:
            hold='pooled' if tag in ('P','Q','U','J','M','N') else ENV[sc]
            src=W/kind/t/hold
            doc=json.loads((src/'stop.json').read_text())
            w=np.fromfile(src/'stop.bin','<f4')
            assert w.size==417 and sha(w)==doc['sha256'] and doc['teacher']==t and doc['kind']==kind
            assert hold=='pooled' or (sc in doc['test'] and set(doc['train'])==set(SC)-set(GROUPS[hold]))
            z.params['joint']=w
            z.prompts=Anchor9(z,tag) if tag in ("D","T","H","E","F") else fast8.Anchor(z,neutral(),True)
            mode=1
            if tag in ('R','U','V','J','S','I','K','M','N'):
                import reliability8 as rel
                second=json.loads((src/'reliability.json').read_text())
                r=np.fromfile(src/'reliability.bin','<f4')
                assert r.size==417 and sha(r)==second['sha256'] and sha(w)==second['stop'] and doc['train']==second['train']
                z.params['joint']=np.concatenate([w,r])
                if tag in ('S','I','K','M','N'):
                    import general9_evidence as evidence
                    evidence.bind(z)
                    mode=12 if tag=='S'else 13
                else:
                    rel.bind(z)
                    mode=11
            seq=benchmark(z,t,seeds,tag,mode=mode)
            assert z.prompts.retries==0
            print(sc,t,tag,hold,len(seq),flush=True)
        z.prompts=None
    del z;gc.collect()

if __name__=='__main__':
    decode(*sys.argv[1:])

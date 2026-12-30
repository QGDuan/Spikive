"""A predicts B, B predicts A. Only actual causal activations and raw V43 mutual responses."""
from sense import *
from train import train_guard
import gc
@t.inference_mode()
def run(tag,scenes):
 root=T/tag;out=root/'pairs';out.mkdir(exist_ok=True)
 for s in scenes:
    dest=out/(s+'.json')
    if dest.exists():continue
    path=root/f'models/{s}.json'
    while not path.exists():time.sleep(.7)
    cfg=read(path);e=scene(s);assert cfg['source']==e.lock
    start=now();R=apertures(e);a,b=Triple(e,R,A),Triple(e,R,H);dst=cpu(e.g)
    rows=[]
    for c,alt in [(a,b),(b,a)]:
        weights={k:c.weights(m)for k,m in cfg['models'].items()if k in ['Nested','Lower','Replay','V33','Anchor']}
        for r in cfg['trace']['starts']:
            if r['group']!=int(c.sub):continue
            q=r['seed'];f=c.query(q);g=alt.query(q)
            rf=rowbank(c,f,q);rg=rowbank(alt,g,q);sf=situation(c,f,q);sg=situation(alt,g,q)
            for k,w in weights.items():
                heads,_=c.run(q,cfg['models'][k],w,dst,f)
                first=describe(c,q,f,heads,rf,sf);second=describe(alt,q,g,heads,rg,sg)
                rows.append(dict(scene=s,seed=q,mask_a=int(c.sub),mask_b=int(alt.sub),family=k,x=first,y=second))
        del weights
    assert len(rows)==len(cfg['trace']['starts'])*len(set(r['family']for r in rows))
    assert not e.token.requires_grad and sha(cpu(e.token))==e.lock['token']
    save(dest,dict(scene=s,ms=now()-start,data=rows))
    print(s,len(rows),round(now()-start),flush=True)
    del c,alt,a,b,e,R,f,g,rf,rg
    gc.collect();t.cuda.empty_cache()
if __name__=='__main__':
 sys.addaudithook(train_guard);setup();run(sys.argv[1],sys.argv[2:]or all_scenes)


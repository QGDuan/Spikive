"""One executable per supervision stream. Every intervention is a refit. No per-scene options."""
from m33base import *
sys.addaudithook(guard_train)
branch=sys.argv[1]
assert branch in ('U','M','D','T')
def isolate(event,args):
 if event!='open' or not isinstance(args[0],str):return
 name=str(Path(args[0]).absolute())
 if branch=='U' and any(x in name for x in ('/labels/','/masks/','/spikive-v33m/runtime/','/spikive-v33m/quality/','/spikive-v33m/models/','/spikive-v33m/direct/','/paired/D/','/paired/M/')):raise PermissionError(name)
 if branch=='M' and '/labels/edge/' in name:raise PermissionError(name)
sys.addaudithook(isolate)
from factorfit import *
import gc
def run(s):
 f=M/f'paired/{branch}/{s}.json'
 if f.exists():return
 tic=now()
 cfg=baseline(s);design=cfg['fit']['V33']['design']
 meta=read(M/f'qa/reproduce/{s}.json')
 p=DATA/f'prefix/{s}.npz'
 assert file_sha(p)==meta['digest']
 with np.load(p)as z:
    r={k:gpu(z[k])for k in z.files if k not in ('idx','source_index')}
    r['phase']=0
    row,idx=z['source_index'],z['idx']
 truth=ok=contact=None
 if branch!='U':
    lab=DATA/f'labels/{s}.npz'
    assert file_sha(lab)==read(M/f'labels/{s}.json')['labels']
    with np.load(lab)as z:
        assert z['seeds'].tolist()==[h['seed'] for h in cfg['trace']['starts']]
        den=z['den'][row,idx]
        truth=gpu(np.ascontiguousarray(z['yes'][row,:,idx].astype('f8')[:,[0,3,2]]/den[:,None].clip(min=1)))
        if branch=='T':truth=truth[:,1:2].expand(-1,3).contiguous()
        ok=gpu((den>0).astype('f8'))
 if branch=='D':
    p=DATA/f'labels/edge/{s}.npz'
    assert file_sha(p)==read(M/f'labels/edge/{s}.json')['labels']
    contact=[]
    with np.load(p)as z:
        for num,den in [('inter','union'),('yes','den')]:
            a,b=z[num].astype('f8'),z[den].astype('f8')
            contact.extend([gpu(a/b.clip(min=1)),gpu((b>0).astype('f8'))])
    contact[1]=contact[1]*r['both'];contact[3]=contact[3]*r['vis']
 models={};logs={}
 for tag in ['Full','Local','Time','Cross','Both']:
    mod='V33' if tag=='Full' else 'No'+tag
    name=branch+tag
    rec=fit_mask(r,mod,design,truth,ok,contact)
    assert rec['grad_error']<1.e-6 and rec['converged'],(s,mod,rec['grad_error'])
    m=dict(rec.pop('parameters'),law=design['law'],angle=design['angle'])
    if tag in ['Local','Both']:assert m['inhibit']==m['fine_local']==0
    if tag in ['Time','Both']:assert m['adapt']==m['fine_adapt']==0
    if tag=='Cross':assert m['crossW']==m['crossB']==0
    if branch=='U' and tag!='Both':
        old=cfg['models']['V33' if tag=='Full'else'V33'+mod]
        rec['max_difference']=max(abs(m[k]-old[k]) for k in theta)
        assert rec['max_difference']<1.e-5
    models[name]=m;logs[name]=rec
 dump(f,dict(scene=s,source=cfg['source'],branch=branch,models=models,fit=logs,ms=now()-tic))
 print(branch,s,round(now()-tic),flush=True)
if __name__=='__main__':
 setup()
 for s in sys.argv[2:] or SC:run(s);gc.collect();t.cuda.empty_cache()

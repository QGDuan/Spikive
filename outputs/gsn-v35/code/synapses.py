"""Fit W14 independently on each new map. No archived weights, decoder outputs, or reference clicks."""
from common35 import *
import inspect,time,traceback,tempfile,shutil
import torch,spatial12 as sp,groups12 as group,ensembles12 as cue,syn12 as syn,fit12 as f
import fusion12 as vote,calibrate12 as cal,release_fit12 as fit,self12_fit as heat,self12_multi as multi
for module in (sp,group,cue,syn,f,vote,cal,fit):
    module.Z=K;module.plan=plan;module.workspace=lambda s:K/'rgb'/s
fit.heat=cal.heat=K/'heat';heat.pub=multi.pub=K/'ply'
assert heat.tmp==fit.heat and f.R==K and not cue.multi
os.environ['T']=str(K/'eval')
sys.path[:0]=[str(V13/'boundary'),str(W/'scale'),str(W/'code')]
import fields
fields.base=K
def load(s,t,names):
    assert s in plan and t=='sam2'
    m=js(K/f'ply/{s}/{t}.json')
    c=None;maps={}
    for name in names:
        assert name in ('linked','hsmall','hlarge','assoc','contrast')
        path=K/('heat' if name.startswith('h')else 'learn')/name/(s+'_'+t)
        meta=js(path.with_suffix('.json'))
        ids=np.fromfile(path.with_suffix('.idx'),'<u2');w=np.fromfile(path.with_suffix('.aff'),'u1').reshape(2048,2048)
        assert (meta['scene'],meta['teacher'],meta['feature'])==(s,t,m['feature_sha'])
        assert (meta['idx'],meta['W'])==(digest(ids),digest(w))
        if c is None:c=ids
        assert len(c)==m['n'] and np.array_equal(c,ids)
        maps[name]=w
    return m,c,maps
fields.load=load
import scale14 as ref,predict14 as code,sparse12
src=inspect.getsource(ref.field)
stamp,check=[l for l in src.splitlines()if 'old_stamp='in l or 'assert sh(raw(old))'in l]
assert 'B13'in stamp and 'sh(c)'in check
src=src.replace(stamp,"    old_stamp=dict(original=sh(raw(old)),idx=sh(c))").replace(check,'')
exec(compile(src,'<same W14 field without a V13 release lookup>','exec'),ref.__dict__)
code.field=ref.field
assert ref.cache==K/'eval'
def link(s):
    # Only the V14 branch of self12_fit.run is needed, without a second unused address dictionary.
    tag=s+'_sam2';root=K/'heat';p=root/f'{tag}_A_64.npz'
    with np.load(p)as obj:g={k:obj[k]for k in obj.files}
    m=js(K/f'ply/{s}/sam2.json');n=m['n'];assert n==int(g['N'])
    mat=heat.estimate(g,24,8)
    c=np.fromfile(K/f'learn/contrast/{tag}.idx','<u2')
    assert len(c)==n and c.max()<2048
    result=heat.project(mat,g,c)
    heat.output('link24',tag,c,result,dict(scene=s,teacher='sam2',n=n,feature=m['feature_sha'],geometry=m['geometry_sha'],pool=digest(p.read_bytes()),steps=24,probe=8))
def run(s):
    t=time.monotonic()
    name=s+'_sam2';m=js(K/f'ply/{s}/sam2.json')
    torch.cuda.reset_peak_memory_stats();torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    cue.compress(s,'sam2');syn.train(s,'sam2',['assoc','contrast'])
    for kind in ('spatial','native'):f.training(s,'sam2',kind)
    vote.calc(s,'sam2',['vote']);torch.set_num_threads(1)
    link(s);torch.cuda.empty_cache()
    multi.run(s,'sam2',(.5,4.,2.),'h');torch.cuda.empty_cache()
    fit.fit_one(s,'sam2','linked')
    torch.backends.cuda.matmul.allow_tf32=True
    with tempfile.TemporaryDirectory(dir=K/'tmp')as folder:
        base=Path(folder);fields.cache=base
        code.learn(s,'sam2',['srisk'])
        sparse12.R=base/'learn';sparse12.Z=K;sparse12.sparse('srisk')
        for kind in ('srisk','srisk8'):
            d=K/'eval/learn'/kind;d.mkdir(exist_ok=True,parents=True)
            for ext in ('aff','idx','json'):
                p=base/'learn'/kind/(name+'.'+ext);p.replace(d/p.name)
    w=K/f'eval/learn/srisk8/{name}'
    label=js(w.with_suffix('.json'))
    clock=K/f'models/time12/{name}.json';end=K/f'models/end14/{name}.json'
    adj=K/f'eval/{s}.adj'
    assert m['feature_sha']==js(clock)['feature_sha']==js(end)['feature']==label['feature']
    assert label['W']==digest(w.with_suffix('.aff').read_bytes()) and label['idx']==digest(w.with_suffix('.idx').read_bytes())
    assert js(clock)['adj_sha']==digest(adj.read_bytes())==js(end)['adj']
    assert (label['scene'],label['teacher'],label['method'])==(s,'sam2','srisk8')
    codes=np.fromfile(w.with_suffix('.idx'),'<u2')
    info=dict(**m,idx=label['idx'],W=label['W'],time_sha=digest(clock.read_bytes()),end_sha=digest(end.read_bytes()),adj_sha=js(clock)['adj_sha'],style='odds',levels=255,method='srisk8',train=plan[s]['train'],seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),unassigned=int((codes==0).sum()),addresses=len(np.unique(codes)))
    save(M/f'synapse/{s}.json',info);save(K/f'ready/{s}.json',info)
    print('PASS',s,m['n'],info['unassigned'],round(info['seconds'],2),flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.43)
    pending=list(sys.argv[1:] or scenes);limit=time.time()+1200
    with torch.no_grad():
        while pending:
            for s in pending.copy():
                if (K/f'ready/{s}.json').exists():pending.remove(s);continue
                if not all((K/f'stages/{s}-{k}.json').is_file()for k in ('time','heat','spatial')):continue
                try:run(s)
                except Exception:print('ERROR',s,traceback.format_exc(),flush=True)
                pending.remove(s);torch.cuda.empty_cache()
            if pending:
                if time.time()>limit:raise TimeoutError(str(pending))
                time.sleep(.7)
    assert all((K/f'ready/{s}.json').exists()for s in (sys.argv[1:] or scenes))

"""Trace the actual birth step of each Gaussian. Keep outcomes and GT out of the decoder."""
from data15 import *
import subprocess, tempfile,time
sys.path.insert(0,str(Z/'pulse'))
import run as pulse
def execute(sc,t,ver,td):
    tag=f'{sc}_{t}';stem=tag+'_'+ver
    seeds=R.parent/'history/in'/(stem+'.json')
    if ver=='U15':
        with np.load(Z/'pulse/models'/(tag+'.npz'))as z:
            z['codes'].tofile(td/'codes');z['gain'].tofile(td/'gain')
            (td/'link.json').write_text(str(z['link']))
        pulse.graph(sc,t).tofile(td/'adj')
    subprocess.run(['node',Z/'code/trace15.cjs',sc,t,ver,td,seeds],check=True)
    ids=np.fromfile(td/(ver+'.bin'),'<i4')
    rec=json.loads((td/(ver+'.json')).read_text())['rec']
    src=R.parent/f'pulse/out/{stem}.npz'
    with np.load(src)as a:
        assert np.array_equal(ids,a['ids'])and len(rec)==len(a['seeds'])
        offsets=a['offsets']
        for k in ['waves','same','cross','stop','wait','terminal','touched']:
            assert np.array_equal(a[k],[r.get(k,0)for r in rec]),k
        assert np.array_equal(a['seeds'],[r['seed']for r in rec])
    data=dict(ids=ids,offsets=offsets,seeds=np.array([r['seed']for r in rec],'<i4'))
    for key,suffix in [('stop','s'),('wait','w'),('ends',None)]:
        packs=[]
        for j,r in enumerate(rec):
            vals=np.array(r['ends'],'<i4')if not suffix else (np.fromfile(td/f'{ver}{j}{suffix}','<i4')if r['seed']>=0 else np.empty(0,'<i4'))
            assert len(vals)==r.get(key if suffix else 'waves',0)
            packs.append(vals)
        data[key]=np.concatenate(packs)
        data[key+'_off']=np.r_[0,np.cumsum(list(map(len,packs)),dtype='i4')]
    data['hash']=sha(ids)
    for key in ['terminal','same','cross','invalid']:data[key]=np.array([r.get(key,0)for r in rec],'<i4')
    temp=R/'trace'/f'{stem}.work'
    with temp.open('wb')as f:np.savez(f,**data)
    temp.replace(temp.with_suffix('.npz'))
    print('verified',stem,len(ids),len(data['ends']),round(float(np.mean(np.diff(data['ends_off']))),2),flush=True)
if __name__=='__main__':
    (R/'trace').mkdir(exist_ok=True)
    jobs=[(s,t,v)for s in SCENES for t in FIELDS for v in ['U15','U14'] if not(R/'trace'/f'{s}_{t}_{v}.npz').exists()]
    while jobs:
        for s,t,v in jobs.copy():
            if not (Z/'pulse/checks'/f'{s}_{t}_{v}.json').exists():continue
            with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:execute(s,t,v,Path(tmp))
            jobs.remove((s,t,v))
        if jobs:time.sleep(5)

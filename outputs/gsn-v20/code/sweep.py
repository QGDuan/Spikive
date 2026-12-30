"""Only native train cameras, frozen inputs and solver history. No eval files."""
from run import *
import time
HERE=Path(__file__).resolve().parents[1]
F=Path('/dev/shm/gsn20')
OLD=meta(N/'metrics/lock')['methods']
PATTERNS=[[0,1,7],[1,1,7],[.5,1,7],[2,1,7],[1,2,7],[1,1,5],[1,1,3]]
LIMIT=384
def trdir(tag):return RAM/f'pulse/out/{tag}.npz'
def draw(sc,t,r):
    tag=job(sc,t)
    info=meta(HERE/f'train/checks/{tag}')
    assert info==meta(N/f'train/checks/{tag}') and len(info['train'])==15
    assert set(info['views'])==set(cameras(sc)[4])
    rnd=np.random.default_rng(20261224)
    with np.load(trdir(tag))as h:
        seen=np.zeros(r['n'],bool)
        seeds=[]
        for k in range(15):
            w=h[f'vis{k}'].astype('d')
            w[seen]=0
            x=rnd.choice(len(seen),6,False,p=w/w.sum())
            seen[x]=1
            seeds.extend(x.tolist())
    assert len(set(seeds))==90
    return seeds
def one(st):
    sc,t=st;tag=job(sc,t)
    m=HERE/f'metrics/fits/{tag}.stim.json'
    tr=F/f'record/{tag}.bin'
    if tr.is_file() and m.is_file():
        assert json.loads(m.read_bytes())['trace']==sha(tr.read_bytes());return
    tic=time.monotonic()
    with tempfile.TemporaryDirectory(dir=F/'tmp')as tmp:
        d=Path(tmp)
        # Log the wider candidate distribution for training, not a test-time shortcut.
        base=OLD['U19']+'+soft'
        rec=build(sc,t,dict(Probe=OLD['U19']),d,[])
        rec['methods']['Probe']=base+'+pulse+record'
        rec['train']=draw(sc,t,rec)
        rec['pulse20']=dict(limit=LIMIT,patterns=PATTERNS)
        (d/'meta.json').write_text(json.dumps(rec))
        subprocess.run(['node','--v8-pool-size=1',HERE/'code/probe.cjs',d],check=True)
        a=np.fromfile(d/'trace','<f4').reshape(-1,22)
        rows=meta(d/'records')
        assert len(rows)==len(PATTERNS)*len(rec['train'])
        assert np.isfinite(a).all() and sum(x['take']for x in rows)==len(a)
        assert (a[a[:,21]==0,13:19]==0).all()
        info=dict(scene=sc,teacher=t,feature=rec['feature'],codes=rec['packs']['groupspread']['codes'],
                  m=rec['pulse20'],trace=sha(a),base=base,train=rec['train'],records=rows,
                  seconds=time.monotonic()-tic)
        (d/'trace').replace(tr)
        m.write_text(json.dumps(info,separators=(',',':')))
        print(tag,len(a),sum(x['decisions']for x in rows),round(info['seconds'],1),flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(int(os.environ.get('JOBS',6)))as pool:
        list(pool.map(one,[(s,t)for s in SCENES for t in FIELDS]))


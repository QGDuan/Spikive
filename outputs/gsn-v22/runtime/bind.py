"""Pick against the current topology, route once through the current field's U16 IDs."""
from start import *
import sys
BRANCHES=('BoundShort','Bound15','Bound30')
def prime(s,t):
    state=meta(J/f'metrics/fits/{job(s,t)}.state.json')
    ids=np.argsort([r['core']for r in state['records']],kind='stable')
    return [state['stimulus'][i] for i in ids[np.linspace(0,len(ids)-1,12).astype(int)]]
def mount(s,t,d,arms):
    info=meta(d/'meta');src=LIVE/s/(t+'.ply')
    f=np.memmap(src,'<f4',mode='r',offset=info['header'],shape=(info['total'],110))[:,61:93]
    src_ids=np.load(src.with_suffix('.parent.npy'));tmp=d/'states'
    for arm in arms:
        if arm not in BRANCHES:raise ValueError('Unknown branch')
        if arm!='BoundShort' and (s,t)!=('scan97','sam1'):raise ValueError('Use the archived scan97 SAM1 long run')
        subprocess.run(['bash','-ec','source "$1"; "$PY" -B archive22.py "$2" --scene "$3" --teacher "$4" --dest "$5"',
                        'bind',J/'fhgs/env.sh',arm,s,t,tmp],check=True,stdout=subprocess.DEVNULL)
        p=tmp/arm/s/(t+'.ply')
        h=meta(p);ix=np.load(p.with_suffix('.u16.npy'));roots=np.load(p.with_suffix('.parent.npy'))
        assert sha(ix)==h['u16_index']and len(ix)==h['n']and ix.dtype==np.int32
        assert 0<=ix.min()and ix.max()<len(f)
        assert sha(roots)==h['parent_sha']and np.array_equal(src_ids[ix],roots)
        v=np.memmap(p,'<f4',mode='r',offset=h['header'],shape=(h['n'],110))
        assert np.array_equal(v[:,61:93],f[ix]) and len(np.unique(ix))==len(f)
        h.update(teacher=t,scene=s,feature=info['feature'],anchor=info['ply'],model22=info['model22'])
        (d/f'{arm}.json').write_text(json.dumps(h))
        (d/f'{arm}.ply').symlink_to(p)
        ix.tofile(d/f'{arm}.uid')

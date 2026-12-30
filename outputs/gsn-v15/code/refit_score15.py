"""Project fully refitted fixed-count and inherited-feature responses in the exact history scorer."""
from data15 import *
import time,sys,subprocess,tempfile,gc
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Z/'history'))
import score15 as s
from scipy.spatial import cKDTree
def inference(sc,t,ver,variant,Q,n):
    arm=variant[0]
    tag=job(sc,t)
    meta_file=Z/f'refit/{arm}/models/{tag}.json'
    m=json.loads(meta_file.read_text())
    path=s.path15(sc,t,ver);hdr,a=ply(path)
    geo=meta(path);assert m['geometry']==geo['geometry_sha'] and a.shape==(n,110)
    if arm=='X':feature=a[:,61:93].copy()
    else:
        parent=np.load(path.with_suffix('.parent.npy'))
        assert geo['parent_sha']==sha(parent)
        _,orig=ply(V/f'ply/{sc}/{t}.ply')
        feature=orig[parent,61:93].copy()
        assert m['feature']==json.loads((Z/f'metrics/{tag}_lift.json').read_text())['old']
    assert sha(feature)==m['feature']
    name=meta_file.with_suffix('.npz')
    assert sha(name.read_bytes())==m['packed']
    picks=s.TMP/f'in/{tag}_{ver}.json'
    q=json.loads(picks.read_text());assert q['n']==n and q['ply_sha']==geo['ply_sha']
    with tempfile.TemporaryDirectory()as folder:
        d=Path(folder)
        x=a[:,:3].copy();adj=cKDTree(x).query(x,k=13,workers=2)[1].astype('<u4')
        take=adj!=np.arange(n)[:,None];take[:,-1]=take[:,:-1].sum(1)<12
        adj[take].reshape(n,12).tofile(d/'adj')
        x.tofile(d/'xyz');feature.tofile(d/'feature')
        with np.load(name)as z:
            z['codes'].tofile(d/'codes');z['gain'].tofile(d/'W')
            (d/'info.json').write_text(str(z['link']))
        (d/'queries.json').write_bytes(picks.read_bytes())
        subprocess.run(['node',Z/'code/refit_score15.cjs',d],check=True)
        info=json.loads((d/'rec.json').read_text())
        ids=np.fromfile(d/'ids','<i4');off=0
        assert len(info)==len(q['rows'])==len(Q)
        out=[]
        for j,stats in enumerate(info):
            item=ids[off:off+stats['n']];off+=stats['n']
            assert stats['seed']==q['rows'][j]['seed'] and stats['id_sha']==sha(item)
            assert all(q['rows'][j][k]==Q[j][k]for k in ('src','x','y'))
            out.append((item,stats))
        assert off==len(ids)
    return out
if __name__=='__main__':
    pending=[(sc,t,arm) for sc in SCENES for t in FIELDS for arm in ['X','I']]
    driver=s.setup_device();s.torch.cuda.set_per_process_memory_fraction(1850*2**20/s.torch.cuda.get_device_properties(0).total_memory)
    s.cv2.setNumThreads(1);s.rows15=inference
    with ThreadPoolExecutor(2)as w:
        while pending:
            for sc,t,arm in pending.copy():
                tag=job(sc,t);ver='X15'if arm=='X' else 'U15'
                if not (Z/f'refit/{arm}/models/{tag}.json').is_file()or not (s.TMP/f'in/{tag}_{ver}.json').is_file():continue
                s.ROOT=Z/f'refit/{arm}';s.FILES=s.ROOT/'scored'
                s.SET[ver]=(arm+'fit',)
                if not s.lock15(sc,t,ver).is_file():
                    s.evaluate(sc,t,ver,w);gc.collect();s.torch.cuda.empty_cache()
                pending.remove((sc,t,arm))
            if pending:time.sleep(3)

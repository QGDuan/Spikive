"""Verify release readback against all four independently exported scan97 PLYs."""
from g10_click import *
def run():
    rec=[]
    with tempfile.TemporaryDirectory() as work:
        sc='scan97';camera=(23,498,376);td=Path(work)
        if '--cold' in sys.argv:
            # Force an empty per-scene cache, keeping independent package files untouched.
            import g10_geometry
            cold=td/'cold';cold.mkdir()
            for name in ('g10','g10_click','g10_store','g10_photons','g10_geometry','g10_sh','g10_common'):
                sys.modules[name].TMP=cold
        q=json.loads((W/'release.json').read_text())
        for t in T:
            source=H/f'ply/{sc}/{t}.ply'
            dest=td/f'{t}.ply'
            ids=invoke(sc,t,source,None,camera,dest,q['policy'])
            ref=ROOT/f'ids/{sc}_{t}_Z.npz';wait(ref)
            with np.load(ref)as z:
                assert np.array_equal(z['ids'],ids) and np.array_equal(z['offsets'],[0,len(ids)])
            assert np.array_equal(ids,np.load(dest.with_suffix('.npy')))
            blob=dest.read_bytes()
            cloud=np.frombuffer(blob,dtype='<f4',offset=blob.index(b'end_header\n')+11).reshape(-1,110)
            f=json.loads(source.with_suffix('.json').read_text())
            data=np.memmap(source,dtype='<f4',mode='r',offset=f['header'],shape=(f['n'],110))
            assert np.array_equal(cloud,data[ids])
            rec.append(dict(teacher=t,scene=sc,view=camera[0],x=camera[1],y=camera[2],
                            count=len(ids),seed=ids[0],ids_sha=sha(ids),ply_bytes=len(blob),ply_sha=sha(blob),
                            exact_order=1,exact_columns=1))
    write(MET/('g10_cold.csv' if '--cold' in sys.argv else 'g10_click.csv'),rec)
if __name__=='__main__':run()

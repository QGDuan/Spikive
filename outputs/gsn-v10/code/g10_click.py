"""Run one new interactive click against an independently exported teacher PLY.
Selection never reads the test polygons, previous ID lists or class names.
"""
import argparse
from g10_predict import *
import g10_photons as photons, g10_store as store
from g10_sh import variants,set_graph
from ply10 import digest

def restore(sc,t):
    folder=Path(os.environ.get('GSN10_BANK',W/'dictionaries'))
    records=read(folder/'manifest.csv')
    item=next(r for r in records if r['scene']==sc and r['teacher']==t)
    kind=item['kind']
    path=TMP/f'net/{sc}'
    if not(path/'geo.npz').exists():photons.restore(sc)
    name=t if kind=='local'else t+'_'+kind
    f=path/(name+'.npz')
    if not f.exists():
        packed=(folder/f'{sc}_{t}.zst').read_bytes()
        assert sha(packed)==item['archive']
        order=store.morton(E.restore(sc,'rgb')[1][:,:3])
        assert sha(order)==item['order']
        save_npz(f,**store.unpack(packed,np.argsort(order),item['digest']))
    else:assert store.payload(store.load_npz(f))==item['digest']
    return kind
def invoke(sc,t,ply,point,camera,dest,policy):
    m=json.loads((H/f'ply/{sc}/{t}.json').read_text())
    assert (m['scene'],m['teacher'])==(sc,t)
    if digest(ply)!=m['ply_sha']:raise ValueError('PLY geometry, fields or ID order differ from this teacher package')
    a=np.memmap(ply,dtype='<f4',mode='r',offset=m['header'],shape=(m['n'],110))
    assert sha(a[:,:61])==m['geometry_sha'] and sha(a[:,61:93])==m['feature_sha']
    kind=restore(sc,t)
    z=load(sc,t,kind)
    assert z.frozen_sha==m['feature_sha']
    meta=json.loads((W/f'proof/{sc}_{t}_{kind}_edges.json').read_text())
    assert all(meta[k]==value for k,value in z.meta.items())
    os.environ['GSN10_SOURCE']='safe'
    release=json.loads((W/'release.json').read_text())
    graph,_,relay=variants(sc,z,amplitude=release['kernel']=='full')
    set_graph(z,graph,relay)
    if policy!='normal':z.prompts=Calibrated(z,'T'if policy=='second'else'CA')
    z.params['joint']=model(kind,t,sc,False)
    evidence.bind(z)
    seed=int(point)if point is not None else int(cli.pick_maps(sc,a,[tuple(camera)])[tuple(camera)])
    if not 0<=seed<len(a):raise ValueError('No visible Gaussian seed at this pixel')
    start=time.perf_counter_ns()
    seq=z.clicks([seed],'joint',1,mode=13)[0]
    ms=(time.perf_counter_ns()-start)/1.e6
    assert len(seq)>0 and seq[0]==seed and sha(z.f.f)==z.frozen_sha
    if dest is not None:
        with ply.open('rb')as handle:header=handle.read(m['header'])
        cli.subset(header,a,seq,dest)
    rec=dict(scene=sc,teacher=t,source=str(ply),branch=kind,policy=policy,seed=seed,n=len(seq),id_sha=sha(seq),
             layers=len(z.trace[0]),ms=ms,feature=z.frozen_sha,selection=str(dest)if dest else None)
    print(json.dumps(rec,ensure_ascii=False))
    return seq
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene',choices=SC);p.add_argument('teacher',choices=T)
    p.add_argument('--ply',type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--id',type=int)
    g.add_argument('--camera',nargs=3,metavar=('VIEW','X','Y'),type=int)
    p.add_argument('--export',type=Path)
    a=p.parse_args()
    policy=json.loads((W/'release.json').read_text())['policy']
    path=a.ply or H/f'ply/{a.scene}/{a.teacher}.ply'
    invoke(a.scene,a.teacher,path,a.id,a.camera,a.export,policy)

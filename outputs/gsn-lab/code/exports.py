"""Export real selected 3D centers with IDs for all A-center clicks."""
from demo import *
from plyfile import PlyData,PlyElement
import csv
def export():
    root=DATA.parent
    names={}
    for file in ('final','final_dtu'):
        for r in csv.DictReader(open(root/'metrics'/(file+'.csv'),encoding='utf-8-sig')):
            if r['method']!='pulse_gate' or r.get('direction','A')!='A' or r.get('click','0')!='0' or r.get('view','23')!='23':continue
            names.setdefault(r['scene'],[]).append(r)
    out=root/'models/selections';out.mkdir(parents=True,exist_ok=True)
    total=0
    for scene,targets in names.items():
        geo=np.load(root.parent/'gsn-interactive/models'/f'{scene}.npz')
        xyz=geo['xyz'];rgb=geo['rgb']
        net=GSNReadout(scene,root.parents[1]/'work/interactive/scenes'/scene/'extended/ray_instant_snn.npz')
        for r in targets:
            s=int(r['seed']);ids,reason=net.click(s)
            assert len(ids)==int(r['n'])
            h=2166136261
            for x in np.sort(ids):h=((h^int(x))*16777619)&0xffffffff
            assert h==int(r['hash'])
            a=np.empty(len(ids),[(k,'<f4') for k in ['x','y','z']]+[(k,'u1') for k in ['red','green','blue']]+[('gaussian_id','<i4')])
            for j,k in enumerate(['x','y','z']):a[k]=xyz[ids,j]
            for j,k in enumerate(['red','green','blue']):a[k]=rgb[ids,j]
            a['gaussian_id']=ids
            t=r.get('name','单罐' if scene=='scan97' else '窗'+str(int(r['idx'])+1))
            fn=out/f"{scene}_{int(r['idx']):02}_{t}_{s}.ply"
            PlyData([PlyElement.describe(a,'vertex')],text=False,byte_order='<').write(str(fn))
            assert np.array_equal(PlyData.read(fn)['vertex']['gaussian_id'],ids)
            total+=1
    print(total,'PLY selections verified against the offline benchmark')
if __name__=='__main__':export()

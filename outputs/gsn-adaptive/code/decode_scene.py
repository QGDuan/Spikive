"""CPU decoding for the delivered adaptive checkpoints. Requires Python 3.9+, NumPy and g++."""
from pathlib import Path
import argparse,json
import numpy as np
from temporal import Temporal,MODES,SCENES
def open_scene(name):
    root=Path(__file__).resolve().parent
    net=root/'net'
    if net.is_dir():
        xyz=np.load(net/'positions'/f'{name}.npy',mmap_mode='r')
        ex=json.loads((net/'examples.json').read_text())[name]
    else:
        import csv
        run=root.parents[2]/'work/interactive/adaptive/guided'/name
        dirs=list((run/'samples').glob('*/net/ready'))
        if len(dirs)!=1:raise RuntimeError('No unique graph')
        net=dirs[0].parent
        xyz=np.load(net.parent/'obs/scene.npz')['xyz']
        with (root.parent/'metrics'/f'results_guided_{name}.csv').open(encoding='utf-8-sig') as f:
            ex=[{'name':r['name'],'seed':int(r['seed']),'n':int(r['n']),'src':int(r['src']),'x':int(r['x']),'y':int(r['y'])}for r in csv.DictReader(f)
                 if r['method']=='guarded' and r['direction']=='A' and r['source']=='True' and r['click']=='0']
    model=Temporal(name,net=net,mode='guarded')
    if len(xyz)!=model.n:raise ValueError('position mismatch')
    return model,xyz,ex
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=SCENES,nargs='?',default='scan97')
    p.add_argument('--mode',choices=MODES,default='guarded')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--seed',type=int)
    group.add_argument('--example',type=int,default=0)
    p.add_argument('--list',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args();model,xyz,examples=open_scene(args.scene)
    if args.list:
        for i,z in enumerate(examples):print(i,z)
        return
    if args.seed is None:
        z=examples[args.example];print(z);s=z['seed']
    else:s=args.seed
    if s<0:raise ValueError('No visible Gaussian at this pixel')
    ids,ends,reads=model.click(s,args.mode)
    if args.seed is None and args.mode=='guarded':assert len(ids)==z['n']
    print(json.dumps(dict(scene=args.scene,mode=args.mode,seed=s,gaussians=model.n,selected=len(ids),read_edges=reads,**model.trace()),ensure_ascii=False))
    if args.out:np.savez_compressed(args.out,ids=ids,xyz=xyz[ids],ends=ends,scene=args.scene,seed=s)
if __name__=='__main__':main()

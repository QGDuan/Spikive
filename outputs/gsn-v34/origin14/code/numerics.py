"""Post-hoc quantization diagnosis. No access from any fitting process to evaluation files."""
from pathlib import Path
import torch,sys,os,json,hashlib,zipfile,numpy as np,csv
R=Path(__file__).resolve().parents[1];O=R.parents[1]
first,full=map(Path,sys.argv[1:])
def digest(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
data=[]
for p in sorted((full/'v12cue').glob('*_sam2.npz')):
    tag=p.stem;s=tag.split('_')[0]
    with np.load(p)as a,np.load(first/'v12cue'/p.name)as b:
        diff=[k for k in a.files if not np.array_equal(a[k],b[k])]
        assert diff==['F']
        idx=a['idx'];F=a['F'];delta=np.max(abs(F-b['F']))
        same=len(a.files)-1
    x=np.load(full/f'eval/features/{tag}.npy');channel=torch.as_tensor(idx.astype('i8'),device='cuda')
    n=torch.bincount(channel,minlength=2048).float().clamp_min(1)
    inp=torch.as_tensor(x,device='cuda')
    def pool():return (torch.zeros((2048,32),device='cuda').index_add_(0,channel,inp)/n[:,None]).cpu().numpy()
    replays=[pool()for _ in range(4)]
    d=max(np.max(abs(y-F))for y in replays)
    distinct=len({digest(a)for a in replays})
    assert d<1.e-5
    row=dict(scene=s,identical_cue_arrays=same,different_cue='F',max_abs_descriptor_delta=float(delta),repeats=4,distinct_repeated_sums=distinct,repeat_max_abs=float(d))
    for k in ['contrast','assoc','linked','W']:
        path=(('eval/learn/srisk8/'if k=='W'else 'learn/'+k+'/')+tag+'.aff')
        u,v=(np.fromfile(root/path,'u1')for root in (first,full))
        row[k+'_changed']=int(np.sum(u!=v))
    data.append(row)
    print(s,distinct,d,row['W_changed'])
with (R/'rounding.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

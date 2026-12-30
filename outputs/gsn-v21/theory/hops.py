"""How much can a second hop on the original address graph possibly cover?
No masks or image scores enter rendering. This probes topology only."""
from pathlib import Path
import sys,numpy as np,json,pandas as pd
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'eval'))
from project import camera,setup,from_ply,render,SimpleNamespace,torch,PLY,sha,digest,js
S=D/'hops'
def arr(y,eligible,source):
    a=y[source]
    b=(y[a].any(0)|a)&eligible
    return b
@torch.no_grad()
def do(s,t):
    tag=s+'_'+t
    p=PLY/s/(t+'.ply')
    root=np.load(p.with_suffix('.parent.npy'))
    h=js(p.with_suffix('.json'))
    assert digest(p)==h['ply_sha']and sha(root)==h['parent_sha']
    with np.load(J.parent/f'gsn-v16/compact/spread/{tag}.npz')as f:
        code=f['codes']
        W=f['gain'].reshape(2048,2048)
    eligible=np.bincount(code,minlength=2048)>0
    eligible[0]=False
    valid=(W>0)&eligible[:,None]&eligible[None,:]
    both=valid|valid.T
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    bg=torch.zeros(3,device='cuda')
    fields=from_ply(p,3);color=torch.zeros(h['n'],3,device='cuda')
    for split,d,folder in [('main',J,'eval'),('confirm',J/'confirm','confirm')]:
        path=S/f'{tag}_{split}.npz'
        if path.exists():continue
        cam={item['view']:item for item in js(d/'objects/cameras.json')[s]}
        prior=pd.read_csv(d/f'eval/fields/{tag}_alpha.csv').set_index('view')
        records=pd.read_csv(d/'objects/tracks.csv')
        recs=records[(records.scene==s)&(records.teacher==t)&(records.geom=='U16')]
        assert len(recs)>0 and recs.inside.eq(1).all()
        ref=js(d/f'metrics/proof/{tag}_U20.json')
        with np.load(Path('/dev/shm/gsn21')/folder/f'blind/out/{tag}_U20.npz')as f:
            ids=f['ids'];offset=f['offsets']
        assert ref['ids_sha']==sha(ids)
        masks={}
        for q,sub in recs.groupby('q'):
            token=ref['trace']['rec'][q]
            seq=ids[offset[q]:offset[q+1]]
            assert sha(seq)==token['sha'] and token['seed']==sub.seed.iloc[0]
            prefix=seq[seq<len(code)]
            assert len(prefix)==1+token['same']+token['cross']+token['terminal']
            fired=prefix[:1+token['same']+token['cross']]
            assert fired[0]==root[token['seed']]
            source=code[fired[0]]
            group=np.unique(code[fired])
            two=arr(valid,eligible,source)
            bi=arr(both,eligible,source)
            extra=valid[group].any(0)
            assert not (two&~bi).any()
            choices=np.stack([two,bi,extra],-1)
            # The three channels are binary labels. Every splat stays in occlusion.
            color.copy_(torch.from_numpy(choices[code[root]].astype('f')))
            masks[f'groups_{q}']=group
            for view in sub.view:
                r=render(camera(cam[view]),fields,pipe,bg,override_color=color)
                alpha=r['rend_alpha'][0].cpu().numpy()
                assert sha(alpha)==prior.loc[view,'alpha_sha']
                a=r['render']
                assert torch.isfinite(a).all()
                masks[f'{q}_{view}']=np.packbits((a>=.5).cpu().numpy().reshape(3,-1),axis=-1)
                del r,a
        np.savez_compressed(path,**masks)
        print(split,s,t,len(recs),round(torch.cuda.max_memory_reserved()/2**20),flush=True)
if __name__=='__main__':
    setup()
    S.mkdir(exist_ok=True)
    for s in 'scan97 scan24 room lounge bonsai horse truck garden'.split():
        for t in ['sam1','sam2','dinov3','radio']:do(s,t)


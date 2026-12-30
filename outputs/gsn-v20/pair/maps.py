"""Project the frozen Pair20 selections. Consume no SAM2 output."""
from pathlib import Path
import sys
J=Path(__file__).resolve().parent
S=J.parent
sys.path.insert(0,str(S/'eval'))
from project import *
def get(s,t,arm,cfg):
    src=PLY/s/(t+'.ply')
    assert digest(src)==cfg['ply']
    path=J/f'proof/{s}_{t}.npz'
    ids={}
    with np.load(path)as f:
        assert all(sha(f[k])==h for k,h in cfg['sha'].items())
        rows=[]
        for which,folder in [('main',S),('extra',S/'large')]:
            q=[r for r in read(folder/'objects/seed20.csv')if (r['teacher'],r['scene'],r['geometry'])==(t,s,'U16')]
            q.sort(key=lambda r:int(r['q']))
            assert len(q)==cfg['split'][which]
            for r in q:
                i=len(rows);assert f['seeds'][i]==int(r['seed'])
                sel=f['ids'][f['off'][i]:f['off'][i+1]]
                assert len(sel) and len(np.unique(sel))==len(sel) and sel[0]==int(r['seed'])
                ids[which,int(r['q'])]=sel
                rows.append(r)
    return src,ids

@torch.no_grad()
def compute(proof):
    cfg=js(proof);s=cfg['scene'];t=cfg['teacher']
    src,ids=get(s,t,'Pair20',cfg)
    model=from_ply(src,3)
    bg=torch.zeros(3,device='cuda')
    color=torch.zeros(len(model._xyz),3,device='cuda')
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    for which,folder in [('main',S),('extra',S/'large')]:
        cams={r['view']:r for r in js(folder/'objects/cameras.json')[s]}
        jobs=defaultdict(list)
        for r in read(folder/'objects/query20.csv'):
            if r['scene']==s:
                for v in r['views'].split('|'):jobs[int(v)].append(int(r['q']))
        controls={int(r['view']):r['alpha_sha']for r in read(folder/f'eval/fields/{s}_{t}_alpha.csv')}
        assert set(controls)==set(jobs)
        masks={}
        for v,qs in jobs.items():
            cam=camera(cams[v])
            for i in range(0,len(qs),3):
                mini=qs[i:i+3]
                color.zero_()
                for j,q in enumerate(mini):color[torch.as_tensor(ids[which,q],device='cuda'),j]=1.
                out=render(cam,model,pipe,bg,override_color=color)
                if i==0:assert sha(out['rend_alpha'][0].cpu().numpy())==controls[v]
                vals=out['render'].cpu().numpy()
                for j,q in enumerate(mini):masks[f'{q}_{v}']=np.packbits(vals[j]>=.5)
                del out
        pack(J/f'views/{which}_{s}_{t}.npz',masks)
    print(s,t,len(ids),flush=True)
if __name__=='__main__':
    setup()
    files=sorted((J/'proof').glob('*.json'))
    assert len(files)==32
    for f in files:compute(f)


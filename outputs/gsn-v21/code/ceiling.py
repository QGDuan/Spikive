"""Fixed-field reachability ceiling on development clicks only, full compositing."""
from project import *
from pathlib import Path
import pandas as pd
J=Path(__file__).resolve().parents[1]
G=J.parent/'gsn-v20'
def main():
    setup()
    table=[]
    for root in [G/'large',G]:
        e=root/'eval'
        cam=js(root/'objects/cameras.json')
        f=pd.read_csv(e/'clicks.csv.gz').query('method=="U20" and inside==1')
        for (s,t),g in f.groupby(['scene','teacher']):
            tag=f'{s}_{t}'
            file=PLY/s/f'{t}.ply'
            parent=np.load(file.with_suffix('.parent.npy'))
            with np.load(J.parent/f'gsn-v16/compact/spread/{tag}.npz')as a:
                code=a['codes'];W=a['gain'].reshape(2048,2048)
            raw=np.memmap(file,'<f4',mode='r',offset=js(file.with_suffix('.json'))['header'],shape=(len(parent),110))
            valid=np.any(raw[:len(code),61:93]!=0,axis=1)
            pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
            model=from_ply(file,3)
            bg=torch.zeros(3,device='cuda')
            control={int(r['view']):r['alpha_sha'] for r in read(e/f'fields/{tag}_alpha.csv')}
            ref=pd.read_csv(e/'reference.csv')
            for v,rows in g.groupby('view'):
                vm=camera(next(r for r in cam[s]if r['view']==v))
                with np.load(e/f'references/{s}_{v}.npz')as masks:
                    data=[]
                    for r in rows.itertuples():
                        ri=ref[(ref.scene==s)&(ref.view==v)&(ref.x==r.tx)&(ref.y==r.ty)].iloc[0]
                        gt=np.unpackbits(masks[f'{int(r.tx)}_{int(r.ty)}'][ri.k],count=r.height*r.width).view(bool)
                        data.append((r,gt))
                def draw(a):
                    values=torch.as_tensor(np.stack(a,axis=1).astype('f')[parent],device='cuda')
                    out=render(vm,model,pipe,bg,override_color=values)
                    assert sha(out['rend_alpha'][0].cpu().numpy())==control[v]
                    return out['render'].cpu().numpy().reshape(3,-1)
                allow,adr,unknown=draw([valid,code>0,~valid])
                for r,gt in data:
                    seed=code[parent[r.seed]]
                    h=W[seed,code]
                    broad=np.maximum(h,W[code,seed])
                    pos,low,strict=draw([valid&(broad>0),valid&(h>0),valid&(h>=128)])
                    a=dict(split=root.name,scene=s,teacher=t,idx=r.idx,q=r.q,name=r.name,size=r.size,view=v,source=r.source,
                           nonempty=np.count_nonzero(valid),valid_code=np.count_nonzero(code),mothers=len(code),
                           coverage=r.coverage,reach=r.reached,selected=r.recall)
                    for k,x in zip(['valid','address','either','direct','fixed'],[allow,adr,pos,low,strict]):
                        a[k]=np.mean(x[gt]>=.5)
                    table.append(a)
            print(root.name,tag,flush=True)
    f=pd.DataFrame(table)
    f.to_csv(J/'dev/ceiling.csv',index=False)
    u=f[f.source==0].groupby(['split','scene','teacher','idx','q']).mean(numeric_only=True).groupby(level=[0,1,2,3]).mean()
    print(u.groupby(level=[0,2]).mean()[['coverage','valid','address','either','direct','fixed','reach','selected']].round(4).to_string())
if __name__=='__main__':
    with torch.no_grad():main()


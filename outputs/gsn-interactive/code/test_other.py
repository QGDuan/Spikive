from common import *
from hierarchy import Bank
from test_scene import save_mask
@torch.no_grad()
def run(base):
    rows=[]
    cv2.setNumThreads(1);torch.set_num_threads(1)
    for key,(source,target) in PAIRS.items():
        r=base/'scenes'/key
        ren=Renderer(r);out=ROOT/'figures'/key;out.mkdir(exist_ok=True)
        pick=np.load(r/'obs'/f'pick{source}.npz')['ids']
        im=getimage(r,target)
        cv2.imwrite(str(out/'second.jpg'),im[:,:,::-1],[1,97])
        methods={p.stem:engine(p) for p in sorted((r/'models').glob('*.npz'))}
        methods['bank']=None
        bank=Bank(r/'bank.npz')
        refs=second(r)
        for info,a,pts in entries(r):
            i=info['idx']
            if i in refs:save_mask(out/f'b{i}_ref.png',refs[i])
            for j,(x,y) in enumerate(pts):
                if i not in refs and j!=0:continue
                seed=int(pick[y,x])
                for label,net in methods.items():
                    if seed<0:ids=np.empty(0,'i4')
                    elif net is None:
                        b=bank.query(seed)[1]
                        ids=bank.ids[b] if b is not None else np.empty(0,'i4')
                    else:ids=net.click(seed)[0]
                    mask=ren.mask(target,ids)
                    if j==0:save_mask(out/f'b{i}_{label}.png',mask)
                    if i in refs:
                        rows.append(dict(**info,click=j,src=source,dst=target,x=x,y=y,seed=seed,method=label,selected=len(ids),**score(mask,refs[i])))
        csvsave('cross.csv',rows)
        print(key,len(refs),len(rows))
        del ren
if __name__=='__main__':run(Path(sys.argv[1]))

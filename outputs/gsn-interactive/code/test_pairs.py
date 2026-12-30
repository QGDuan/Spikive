from common import *
import hashlib
@torch.no_grad()
def run(base):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    rows=[];imgs=[]
    for key in ('truck','garden','room'):
        r=base/'scenes'/key
        source,other=PAIRS[key]
        for variant in ('raw','repaired','raw_73','repaired_73'):
            d=base/'paired'/variant/key;meta=json.loads((d/'meta.json').read_text())
            ren=Renderer(d)
            pick=np.load(d/'obs'/f'pick{source}.npz')['ids']
            for t in [source,other]:
                im=ren.photo(t);ref=getimage(r,t)/255
                diff=((im-ref)**2).mean()
                imgs.append(dict(scene=key,version=variant,view=t,n=len(ren.rgb),psnr=-10*np.log10(diff),initial=meta['initial_sha256']))
                o=ROOT/'figures'/'fits'
                o.mkdir(exist_ok=True)
                cv2.imwrite(str(o/f'{key}_{variant}_{t}.jpg'),(im[:,:,::-1]*255).astype('u1'),[1,96])
            for m in sorted((d/'models').glob('*.npz')):
                net=engine(m)
                for info,gt,pts in entries(r):
                    for j,(x,y) in enumerate(pts):
                        s=int(pick[y,x])
                        ids=net.click(s)[0] if s>=0 else np.array([],np.int32)
                        a=ren.mask(source,ids)
                        rows.append(dict(**info,variant=variant,method=m.stem,click=j,seed=s,**score(a,gt)))
            print(key,variant,imgs[-2]['psnr'],imgs[-1]['psnr'],len(ren.rgb))
            del ren
        assert len(set(a['initial'] for a in imgs if a['scene']==key))==1
    csvsave('pair_rgb.csv',imgs);csvsave('pair_masks.csv',rows)
if __name__=='__main__':run(Path(sys.argv[1]))

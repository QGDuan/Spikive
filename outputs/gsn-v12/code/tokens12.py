"""Refresh the matching pre-PCA teacher grid for the self-stimulation experiment."""
import os,sys
from spatial12 import *
import torch
@torch.inference_mode()
def main(t):
    torch.set_num_threads(2)
    if t=='dinov3':
        os.environ['D311_RAYS']=str(R/'eval/rays')
        os.environ['D311']=str(R/'tokenprep')
        from d311lift import load_teacher
        m=load_teacher()
        def tokens(x):return m.extract(x)['native'].cpu().numpy().astype('f2')
    else:
        assert t=='radio'
        import r4_extract
        torch.cuda.set_per_process_memory_fraction(.4)
        m=r4_extract.load('v4h')
        def tokens(x):return r4_extract.feature(m,x,1280)
    for sc,r in plan.items():
        dst=R/'grids'/t/sc;dst.mkdir(parents=True,exist_ok=True)
        for v in r['train']:
            assert v not in r['test']
            p=dst/f'{v}.npy'
            if p.exists():continue
            with Image.open(workspace(sc)/'images_undistorted'/r['files'][str(v)])as im:
                rgb=np.asarray(im.convert('RGB')).copy()
            z=tokens(rgb);assert np.isfinite(z).all()
            with p.with_suffix('.part').open('wb') as f:np.save(f,z)
            p.with_suffix('.part').replace(p)
            print(t,sc,v,sha(z),sha(rgb),z.shape,flush=True)
if __name__=='__main__':main(sys.argv[1])

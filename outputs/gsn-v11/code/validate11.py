"""Verify all mask projections directly in RGB against the independent 32-channel route.
Score only using the genuine RGB alpha-composited channels and retain all discrepancies.
"""
from p11eval import *
import g10_linear as renderer
from pathlib import Path
raw=Path(renderer.__file__).read_text()
a=raw.index('                m=min(size,3)')
b=raw.index('                refs=',a)
raw=raw[:a]+'''                assert torch.isfinite(x).all() and torch.isfinite(alpha).all()
                rgb=[]
                for j in range(0,size,3):
                    nc=min(size-j,3)
                    if j>0:
                        R.rgb.zero_()
                        R.rgb[:,:nc].copy_(buf[:,j:j+nc])
                        frame=R.render(R.camera(v),R.m,R.pipe,R.bg,override_color=R.rgb)
                        assert torch.equal(alpha,frame['rend_alpha'][0])
                    cval=frame['render'][:nc]
                    assert torch.isfinite(cval).all()
                    rgb.append(cval)
                actual_rgb=torch.cat(rgb,0)
                pixels=actual_rgb>=.5
                different=pixels!=(x>=.125)
                delta=(actual_rgb-4*x).abs()
                if different.any():
                    print('RGB discrepancy',v,pos,int(different.sum()),float(delta[different].max()),float((actual_rgb[different]-.5).abs().max()),flush=True)
                ok=torch.isfinite(delta).all()
'''+raw[b:]
env=dict(vars(renderer))
exec(compile(raw,'<direct RGB validation>','exec'),env)
v.project=env['project']
if os.getenv("V11_RGB"):
    import p11eval
    p11eval.met=Path(os.environ["V11_RGB"]);p11eval.met.mkdir(parents=True,exist_ok=True)
run(sys.argv[1:])

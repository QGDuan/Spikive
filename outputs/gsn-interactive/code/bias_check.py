"""Paired bias controls for the synchronous decoder. No change to the sparse W or click."""
from dataclasses import replace
from common import *
from test_scene import setup_device

@torch.no_grad()
def run(base):
    driver=setup_device()
    stats=[]
    for scene,(src,dst) in PAIRS.items():
        r=base/'scenes'/scene
        picks=np.load(r/'obs'/f'pick{src}.npz')['ids']
        ren=Renderer(r)
        second_ref=second(r)
        for layout in ('ray','near'):
            model=Network.load(r/'extended'/f'{layout}_instant_snn.npz')
            assert model.decay==0
            biases={'learned':model.Bn,'constant':np.full_like(model.Bn,-.79),'median':np.full_like(model.Bn,np.median(model.Bn))}
            for i in range(10):
                biases[f'shuffle{i}']=np.random.default_rng(320+i).permutation(model.Bn)
            engines={label:Fast(replace(model,Bn=b)) for label,b in biases.items()}
            for info,ref,pts in entries(r):
                idx=info['idx']
                sam=cv2.imread(str(ROOT/'figures'/scene/f'{idx}_sam.png'),0)>0
                for j,(x,y) in enumerate(pts):
                    seed=int(picks[y,x]);cache={}
                    for name,engine_ in engines.items():
                        ids=engine_.click(seed)[0].copy() if seed>=0 else np.empty(0,'i4')
                        key=np.sort(ids).tobytes()
                        if name=='learned':basekey=key
                        if key not in cache:
                            u=ren.mask(src,ids);other=iou(ren.mask(dst,ids),second_ref[idx]) if idx in second_ref else ''
                            cache[key]=(iou(u,ref),other,iou(u,sam) if j==0 else '')
                        primary,secondary,sam_score=cache[key]
                        stats.append(dict(scene=scene,idx=idx,size=info['size'],click=j,seed=seed,layout=layout,bias=name,median_theta=float(-np.median(biases[name])) if idx==0 and j==0 else '',changed=int(key!=basekey),selected=len(ids),iou=primary,cross=secondary,sam=sam_score))
            print(scene,layout,flush=True)
        del ren
    csvsave('bias_check.csv',stats)
    summary=[]
    def mean(a):return float(np.mean(a))
    for layout in ('ray','near'):
        for b in ('learned','constant','median','shuffle'):
            rows=[r for r in stats if r['layout']==layout and r['bias'].startswith(b)]
            centers=[r for r in rows if not r['click']]
            scores=[mean([r['iou'] for r in centers if r['bias']==v]) for v in sorted(set(r['bias'] for r in centers))]
            q=dict(layout=layout,bias=b,n_runs=len(scores),iou=mean(scores),minimum=min(scores),maximum=max(scores),second=mean([r['cross'] for r in centers if r['cross']!='']),small=mean([r['iou'] for r in centers if r['size']=='small']),large=mean([r['iou'] for r in centers if r['size']=='large']),sam=mean([r['sam'] for r in centers]),five=mean([r['iou'] for r in rows]),changed=mean([r['changed'] for r in centers]))
            print(layout,b,*(f'{q[v]:.4f}' for v in ('iou','minimum','maximum','second','five','changed','sam')))
            summary.append(q)
    csvsave('bias_summary.csv',summary)
    (ROOT/'metrics'/'bias.js').write_text('window.BIAS='+json.dumps(summary,separators=(',',':'))+';')
if __name__=='__main__':run(Path(sys.argv[1]))

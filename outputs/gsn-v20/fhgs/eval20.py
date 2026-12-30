"""Full native rasterization, after the fit has been sealed."""
from reconstruct20 import *
from fit19 import target,grids
from non_diff_mechanism import _C
from utils.training import _ssim
from unittest.mock import patch
import cv2
sys.path.insert(0,str(RGB))
from render19 import single_head,apply_head
sys.path.pop(0)
cv2.setNumThreads(1)
OUT=D/'held'
OUT.mkdir(exist_ok=True)

def u8(z):
    return np.rint(z.clamp(0,1).permute(1,2,0).cpu().numpy()*255.).astype('u1')
def edge(x):
    return cv2.Canny(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),70,140)>0
def canny(result,truth):
    a,b=edge(result),edge(truth)
    def hit(x,y):
        near=cv2.dilate(y.astype('u1'),np.ones((3,3),'u1'))>0
        return float((x&near).sum())/max(1,int(x.sum()))
    p,r=hit(a,b),hit(b,a)
    return dict(edge_f1=2*p*r/max(p+r,1e-10),edge_precision=p,edge_recall=r)

def image_metrics(y,gt,alpha,window):
    error=y-gt
    stat=torch.stack([-10*torch.log10(error.square().mean()),_ssim(y,gt,window,11,3),error.abs().mean(),
        .5*(error.diff(dim=1).abs().mean()+error.diff(dim=2).abs().mean()),
        alpha.mean(),(alpha>=.5).float().mean(),(alpha==0).float().mean()])
    val=stat.tolist();assert np.isfinite(val).all()
    return dict(zip('psnr ssim mae edge_mae alpha coverage zero'.split(),val))
def crop(array,width=224):
    h,w=array.shape[:2]
    return array[(h-width)//2:(h-width)//2+width,(w-width)//2:(w-width)//2+width].copy()
def feature_metrics(sf,guide):
    norm=guide.norm(dim=0);valid=norm>0
    mu=sf/sf.norm(dim=0).clamp_min(1e-12)
    y=guide/norm.clamp_min(1e-12)
    cos=(mu*y).sum(0)
    return float((cos*valid).sum()/valid.sum().clamp_min(1))

@torch.no_grad()
def field_eval(s,t,d,subset_name):
    tag=job(s,t)
    held=d.held
    training=not held
    src=initial(s,t)
    if subset_name=='base':
        variants=VARIANTS[:4]
    else:
        variants=VARIANTS[4:]
    if training:
        views=np.array(d.train)[np.linspace(0,len(d.train)-1,3).astype(int)].tolist()
        assert set(views)<=set(d.train)
        grids0,proof={},{}
    else:
        views=d.held
        grids0,proof=grids(s,t,False)
        assert set(grids0)<=set(views) and set(views).isdisjoint(check(s,t)['train'])
    netfile=RGB/'models'/(tag+'_net')
    netbytes=netfile.with_suffix('.npz').read_bytes()
    meta=json.loads(netfile.with_suffix('.json').read_text())
    assert meta['teacher']==t and meta['scene']==s and sha(netbytes)==meta['payload_sha']
    net=single_head(netbytes,'R19')
    rows=[];crops={};summary=[]
    for variant in variants:
        model,origin=field(s,t,variant,src)
        same=sha(model._semantic.cpu().numpy())
        assert same==sha(src[0]._semantic[origin].cpu().numpy())
        meta=dict(scene=s,teacher=t,stage=variant,points=len(model._xyz),parents=len(origin.unique()),
                 base_ids=sha(origin.cpu().numpy().astype('i4')),feature=same,
                 xyz=sha(model._xyz.cpu().numpy()),scale=sha(model._scaling.cpu().numpy()),
                 rotation=sha(model._rotation.cpu().numpy()),rgb=sha(model._features_dc.cpu().numpy()),
                 opacity=sha(model._opacity.cpu().numpy()),low=int((model.get_opacity<.05).sum()))
        summary.append(meta)
        for v in views:
            src_rgb=d.gt[v]
            sem=None
            if v in grids0:
                sem=target(grids0[v],src_rgb)
                d.cam[v]._semantic_cuda_cache=sem
            raster=_C.rasterize_gaussians
            aux=[]
            def intercept(*args):
                raw=raster(*args)
                aux.append(raw[2])
                return raw
            with patch.object(_C,'rasterize_gaussians',intercept):
                out=live_render(d.cam[v],model,d.pipe,d.bg)
            d.cam[v]._semantic_cuda_cache=d.cam[v]._semantic_cpu
            rgb=out['render'];a=out['rend_alpha']
            if sem is not None:
                assert out['semantic'].data_ptr()==sem.data_ptr()
                cosine=feature_metrics(aux[0],sem)
            else:cosine=''
            images={variant:rgb.clamp(0,1)}
            if not training and variant in ['D19','GeoFixed20','GeoDense20']:
                images[variant+'+R19']=apply_head(rgb,a,net,'R19')
            truth=u8(src_rgb)
            for name,y in images.items():
                color=u8(y)
                metrics=image_metrics(y,src_rgb,a,d.window)
                values=dict(scene=s,teacher=t,stage=name,view=v,points=len(model._xyz),split='train_sample' if training else 'held',
                        **metrics,**canny(color,truth),cosine=cosine,grid=proof.get(v,''),rgb8=sha(color))
                rows.append(values)
                if not training and t=='sam1' and v==views[len(views)//2]:
                    crops['truth']=crop(truth);crops[name]=crop(color)
            del out,images,aux,sem,rgb,a
        del model
    if crops:
        np.savez_compressed(OUT/f'{tag}_{subset_name}.npz',**crops)
    if not training and subset_name=='base':
        d19=[r for r in rows if r['stage']=='D19']
        r0,=[r for r in read(RGB/'metrics/fields.csv')if r['stage']=='D19'and r['scene']==s and r['teacher']==t]
        for k in ['psnr','ssim','alpha','coverage','edge_mae']:
            assert abs(np.mean([r[k] for r in d19])-float(r0[k]))<1e-5,(s,t,k)
        # Ensure the 32D target and projection match V19. Changed DC has no alpha effect.
        expected={int(r['view']):float(r['cosine'])for r in read(Z/'fhgs/held'/f'{tag}.csv')
                  if r['arm']=='R18'and r['prune']=='keep' and r['cosine']}
        assert set(expected)==set(grids0)
        for r in d19:
            if r['cosine']!='':
                assert abs(r['cosine']-expected[r['view']])<1e-5,(s,t,r['view'],r['cosine'],expected[r['view']])
    return rows,summary

def ready(which):
    assert files()==json.loads((D/'lock.json').read_text())['files']
    sealed=json.loads((D/'sealed.json').read_text())
    assert len(sealed)==32
    for name,digest in sealed.items():assert sha((D/'metrics'/f'{name}.json').read_bytes())==digest
    if which=='geo':
        assert json.loads((LIVE/'plan').read_text())['code']==sha((D/'live20.py').read_bytes())
        archive=json.loads((LIVE/'closed').read_text());assert len(archive)==32
        for tag,digest in archive.items():
            assert sha((LIVE/f'{tag}.json').read_bytes())==digest
            r=json.loads((LIVE/f'{tag}.json').read_text())
            assert sha((LIVE/f'{tag}.csv').read_bytes())==r['trajectory']

def start_eval(which):
    ready(which)
    driver=setup()
    torch.cuda.set_per_process_memory_fraction(3100*MIB/torch.cuda.get_device_properties(0).total_memory)
    rows=[];metadata=[]
    for s in SCENES:
        for split in ['held','train']:
            d=load_views(s,split=='held')
            for t in FIELDS:
                tick=time.monotonic()
                name=OUT/f'{job(s,t)}_{split}_{which}.csv'
                if not name.exists() or not name.with_suffix('.json').exists():
                    vals,info=field_eval(s,t,d,which)
                    dump(name,vals)
                    if split=='held':name.with_suffix('.json').write_text(json.dumps(info,indent=1))
                    del vals,info
                rows.extend(read(name))
                if split=='held':metadata.extend(json.loads(name.with_suffix('.json').read_text()))
                print(s,t,split,which,'frames',len(rows),'reserved_mib',torch.cuda.max_memory_reserved()/MIB,
                      'seconds',round(time.monotonic()-tick,3),flush=True)
                gc.collect();torch.cuda.empty_cache()
            del d
    dump(D/f'{which}_frames.csv',rows)
    dump(D/f'{which}_fields.csv',metadata)

if __name__=='__main__':
    assert sys.argv[1] in ['base','geo']
    start_eval(sys.argv[1])

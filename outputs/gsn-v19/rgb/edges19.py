"""Secondary diagnostic. Original V8/V10 Canny definition, image sharpness and radiometric coverage."""
from stats19 import *
from render19 import apply_head
import cv2
def u8(z):
    return np.rint(z.clamp(0,1).permute(1,2,0).cpu().numpy()*255.).astype('u1')
def canny(x):
    return cv2.Canny(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),70,140)>0
def score(a,b):
    h=lambda x,y:(x&(cv2.dilate(y.astype('u1'),np.ones((3,3),'u1'))>0)).sum()/max(x.sum(),1)
    p,r=h(a,b),h(b,a)
    return dict(edge_f1=2*p*r/max(p+r,1e-10),edge_precision=p,edge_recall=r,density=a.mean(),density_gt=b.mean())
def extra(data,s,t,v,stage,y,a,d,save=False):
    gt=d.gt[v]
    b=u8(y)
    rev=canny(u8(gt))
    f=score(canny(b),rev)
    mask=a[0]>=.5
    mask_err=lambda m:float(((y-gt).abs().mean(0)*m).sum()/m.sum().clamp_min(1))
    fp='';digest8=''
    if save:
        out=ROOT19/'renders'/s/t/(str(v)+'_'+stage+'.png')
        out.parent.mkdir(exist_ok=True,parents=True)
        Image.fromarray(b).save(out,compress_level=3)
        with Image.open(out)as img:assert np.array_equal(np.asarray(img),b)
        fp=str(out.relative_to(ROOT19));digest8=sha(b)
    data.append(dict(scene=s,teacher=t,view=v,stage=stage,**f,visible_mae=mask_err(mask),mae_low_alpha=mask_err(~mask),
        valid_pixels=int(mask.sum()),low_alpha_pixels=int((~mask).sum()),black=float((y.amax(0)<=1/255).float().mean()),
        psnr=float(view(y,gt,d)[0]),file=fp,rgb_sha=digest8))
def tab(data,dest):
    keys=['edge_f1','edge_precision','edge_recall','density','density_gt','visible_mae','black','psnr']
    fields=aggregate(data,['scene','teacher','stage'],keys)
    scenes=aggregate(fields,['scene','stage'],keys)
    rows=scenes+[dict(scene='mean',**v)for v in aggregate(scenes,['stage'],keys)]
    dump(dest/'edge_views.csv',data)
    dump(dest/'edge_summary.csv',rows)
    print(rows[-4:])
@torch.no_grad()
def extra_eval():
    driver=init19()
    check()
    assert json.loads((DEST/'lock.json').read_text())['files']==cold_files()
    main=[];cold=[]
    for s in SCENES:
        d=trace19(s,True)
        for t in FIELDS:
            m,h,x,y,r=model19(s,t)
            head=single_head(netpath(s,t).with_suffix('.npz').read_bytes(),'R19')
            alphas={}
            for v in d.held:
                out=render(d.cam[v],m,d.pipe,d.bg)
                z=out['render'].clamp(0,1);a=out['rend_alpha']
                alphas[v]=a.contiguous().clone()
                pred=apply_head(z,a,head,'R19')
                extra(main,s,t,v,'R18',z,a,d,v==d.held[len(d.held)//2] and t=='sam1')
                extra(main,s,t,v,'R19',pred,a,d,True)
            prop=decode(dcpath(s,t).with_suffix('.zst').read_bytes(),len(x))
            dy=apply_dc(y,prop,'D19')
            m._features_dc[:,0].copy_(torch.tensor(dy[:,6:9],device='cuda'))
            assert digest(h,matrix(x,m))==meta(dcpath(s,t))['results']['D19']['ply_sha']
            for v in d.held:
                out=render(d.cam[v],m,d.pipe,d.bg)
                z=out['render'].clamp(0,1);a=out['rend_alpha']
                assert torch.equal(a,alphas[v])
                extra(main,s,t,v,'D19',z,a,d,v==d.held[len(d.held)//2])
            del m,x,y,dy,prop,head,alphas,out
            gc.collect();torch.cuda.empty_cache()
        print('PNG',s,len(main),sum((ROOT19/r['file']).stat().st_size for r in main if r['file']),flush=True)
        del d;gc.collect();torch.cuda.empty_cache()
    tab(main,M)
    for s in SCENES:
        d=cold_views(s,True)
        m,ref=cold_model(s)
        head=single_head((DEST/'models'/f'{s}.npz').read_bytes(),'R19')
        for v in d.held:
            out=render(d.cam[v],m,d.pipe,d.bg)
            z=out['render'].clamp(0,1);a=out['rend_alpha']
            pred=apply_head(z,a,head,'R19')
            extra(cold,s,'cold',v,'V10_8140',z,a,d)
            extra(cold,s,'cold',v,'R19',pred,a,d,True)
        del d,m,head,out;gc.collect();torch.cuda.empty_cache()
    tab(cold,DEST)
if __name__=='__main__':extra_eval()

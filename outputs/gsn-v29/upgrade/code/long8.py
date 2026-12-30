"""Held out by the matching archive, never by the quality of an image."""
from reconstruct import *
from fast import fast
def getrgb(c):
    path=Path(c['source'])
    assert sha(path.read_bytes())==c['sha256']
    rgb=np.asarray(Image.open(path).convert('RGB'))
    assert list(rgb.shape[:2])[::-1]==c['size'] and c['K'][2:]==[e/2 for e in c['size']]
    return rgb
def main():
    trial='--trial' in sys.argv
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.22)
    allc=read(Z.parent/'gsn-v23/objects/cameras.json')
    plan=read(U/'metrics/lineage.json')
    for s in sorted(allc):
        dest=U/('work/trial8'if trial else'long8')/s
        if (dest/'metrics.json').exists():continue
        dest.mkdir(exist_ok=True,parents=True)
        source=Z.parent/f'gsn-v14/ply/{s}/sam2.ply'
        cams={c['view']:c for c in allc[s]}
        vs=plan[s]['train'];held=plan[s]['held']
        assert set(vs)==set(cams)-set(held) and len(vs)>=15 and held and sum(plan[s]["principal"])==8140
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        m=Scene(source)
        frames={i:image(getrgb(cams[i])) for i in vs}
        settings={i:setting(cams[i],3)for i in vs}
        rates=[(m.dc,.00075),(m.rest,.00004),(m.op,.0025),(m.radius,.0005),(m.quat,.0001)]
        opt=torch.optim.Adam([dict(params=[v],lr=lr)for v,lr in rates],fused=True,eps=1e-15)
        rng=np.random.default_rng(29130);steps=6 if trial else 1860
        seq=np.concatenate([rng.permutation(vs) for _ in range(steps//len(vs)+1)])[:steps]
        log=[];t0=time.monotonic()
        for tick,i in enumerate(seq,1):
            for group,(_,lr) in zip(opt.param_groups,rates):group['lr']=lr*(.1+.9*.5*(1+math.cos(math.pi*tick/steps)))
            opt.zero_grad(set_to_none=True)
            pred,alpha=fast(m,settings[i]);gt=frames[i]
            l=(pred-gt).abs().mean()
            loss=.8*l+.2*(1-ssim(F.avg_pool2d(pred,2),F.avg_pool2d(gt,2)))
            loss.backward();opt.step()
            if tick%256==0 or tick==steps:
                log.append(dict(step=tick,l1=float(l.detach()),loss=float(loss.detach()),sec=time.monotonic()-t0))
                assert math.isfinite(log[-1]['loss'])
        meta=m.export(dest/'sam2.ply');old=Scene(source)
        assert meta['feature_sha']==read(source.with_suffix('.json'))['feature_sha']
        records=[]
        with torch.no_grad():
            for i in held:
                rgb=getrgb(cams[i]);gt=image(rgb);view=setting(cams[i],3)
                y0,a0=old.render(view);y1,a1=m.render(view)
                r0=metrics(y0,gt,a0);r1=metrics(y1,gt,a1)
                records.append(dict(view=i,base=r0,refined=r1))
                if i in held:
                    panel=np.concatenate([rgb,pic(y0),pic(y1)],axis=1)
                    Image.fromarray(panel).save(dest/f'{i}.png')
        stats=dict(scene=s,steps=plan[s]["principal"]+[steps],logs=log,source=sha(source.read_bytes()),cloud=meta['ply_sha'],ids=meta['xyz_sha'],
            frozen=meta['feature_sha'],n=m.n,timer_s=time.monotonic()-start,train_s=log[-1]['sec'],train=vs,exclude=[],
            order=sha(np.asarray(seq,'i4')),held=records,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        write(dest/'metrics.json',stats)
        print(s,m.n,len(vs),len(records),round(stats['timer_s'],2),round(stats['peak_mib']),[float(round(np.mean([r[x]['psnr']for r in records]),3))for x in ['base','refined']],flush=True)
        del m,old,frames,settings,opt,rates,pred,alpha
        torch.cuda.empty_cache()
        if trial:break
if __name__=='__main__':main()

"""New run in its own directory. Reuses only frozen teacher data, camera poses and initialization."""
from pathlib import Path
import torch, json, sys, numpy as np, time, csv, hashlib
from more_train import make_trainer
from dtu_scene import config
OUT=Path(__file__).resolve().parents[1]
RUN=OUT.parents[1]/'work/interactive'
def longer(sc,end,version):
    target=RUN/'rbf/long'/version/sc
    target.mkdir(parents=True,exist_ok=True)
    c=config(RUN/'scenes'/sc/'config.json')
    if version.startswith(('fixed','repeat')):c['project']=RUN/'corrected'
    # Cache regeneration, when needed, is isolated from the original scene.
    src=c['workspace']
    im=list((src/'images_undistorted').glob('*.png'))
    if not all((src/'semantics'/(i.stem+'.pt')).is_file() for i in im):
        from core.feature import FeatureExtractor
        from utils import Config
        work=RUN/'rbf/long/recovered'/sc
        work.mkdir(exist_ok=True,parents=True)
        for k in ['images','images_undistorted','cameras.bin','images.bin','points3D.bin','points3d_with_features.ply']:
            if not (work/k).exists():(work/k).symlink_to((src/k).resolve())
        cfg=Config()
        cfg._data['workspace']['root']=str(work)
        cfg._data['output']['save_visualization']=False
        c.update(workspace=work,input_path=work/'images')
        if not all((work/'semantics'/(i.stem+'.pt')).is_file() for i in im):
            extractor=FeatureExtractor.from_config(cfg,input_path=str(work/'images_undistorted'))
            extractor.run();extractor.unload()
        assert len(im)>0 and all((work/'semantics'/(i.stem+'.pt')).is_file() for i in im)
        # Compare normalized projected teacher vectors with the surviving old cache.
        worst=0.
        for v in (RUN/'scenes'/sc/'obs').glob('fr*.npz'):
            t=int(v.stem[2:])
            a=np.load(v);mask=a['peak']>0
            f=torch.load(work/f'semantics/{t:04d}.pt',map_location='cpu',weights_only=True)
            pred=torch.nn.functional.normalize(f[:,a['y'],a['x']].T.contiguous(),dim=1).half().numpy()
            worst=max(worst,float(abs(pred[mask]-a['f'][mask]).max(initial=0)))
        print('Teacher replay max old normalized FP16 discrepancy',worst,flush=True)
    f0=c['workspace']/'points3d_with_features.ply'
    sha=hashlib.sha256(f0.read_bytes()).hexdigest()
    c['gsn']['examples']=[]
    c['model']=str(target/'gs_model'/f'gs_{end}.ply')
    if Path(c['model']).exists():raise FileExistsError('completed trajectory already exists')
    (target/'config.json').write_text(json.dumps(c,indent=2,default=str))
    start=time.perf_counter()
    tr=make_trainer(c,target,end,prepared=True)
    from core import renderer
    import non_diff_mechanism
    assert str(c['project']) in non_diff_mechanism._C.__file__
    assert not tr.gaussians.get_semantic.requires_grad
    print(renderer.__file__,non_diff_mechanism._C.__file__)
    print('Frozen teacher',sha,flush=True)
    tr.save_iterations=sorted({i for i in [750,1500,2500,3000,3300,4500,5500,7500,8500,10000,11500,14500,18000,24000,end] if i<=end})
    tr.test_iterations=[]
    (target/'training.json').write_text(json.dumps(dict(init_sha256=sha,cfg=tr.cfg,checkpoints=tr.save_iterations,renderer=renderer.__file__,extension=non_diff_mechanism._C.__file__),indent=2,default=str))
    compute=tr.loss_computer
    records=[]
    def trace(pkg,cam,i):
        losses=compute(pkg,cam,i)
        if version=="fixed_low":
            from alpha_correction import low_coverage
            losses=low_coverage(losses,pkg)
        if version in ('fixed_mass','repeat_mass'):
            from alpha_correction import adjust
            losses=adjust(losses,pkg)
        if i%50==0 or i==1:
            r=dict(scene=sc,version=version,iteration=i,sec=time.perf_counter()-start,n=int(tr.gaussians.num_points),view=cam.image_name,
                alpha=float(pkg['rend_alpha'].detach().mean()),**{k:float(losses[k].detach()) for k in ['total','rgb','feature_gt','feature_cf','normal']})
            if not np.isfinite(r['total']):raise ValueError('nonfinite objective')
            records.append(r)
            with (OUT/'metrics'/f'train_{version}_{sc}.csv').open('w') as f:
                w=csv.DictWriter(f,list(r));w.writeheader();w.writerows(records)
        return losses
    tr.loss_computer=trace
    try:tr.run()
    finally:tr.cleanup()
    assert hashlib.sha256(f0.read_bytes()).hexdigest()==sha
    print(sc,'DONE',time.perf_counter()-start,flush=True)
if __name__=='__main__':longer(sys.argv[1],int(sys.argv[2]),sys.argv[3])

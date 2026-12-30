"""Evaluate a completed release with the old A/B prompts and no newer prompts.
Reads immutable IDs first, optical and contour ledgers second. V13 check mode
recomputes all of V13 but keeps the development plots entirely in scratch.
"""
from history14 import *
from history14_ui import picks
import pandas as pd
dest=HERE.parent
dry='--audit-v13' in sys.argv
tag='W13' if dry else 'W14'
Z=V if dry else dest
temp=Path(os.environ['T'])/('audit' if dry else 'pairs')
temp.mkdir(exist_ok=True,parents=True)
out=temp if dry else HERE
def ids_for(scene,t,root,tag,q):
    path=root/f'metrics/p11_ids/{scene}_{t}_{tag}.npz'
    a=np.load(path)
    n=0;items={}
    ids=a['ids'];off=a['offsets']
    for k,r in q.items():
        if r['source']!='True':continue
        cut=ids[off[n]:off[n+1]]
        assert a['seeds'][n]==int(r['picked']) and hashlib.sha256(cut).hexdigest()==r['sha256'] and int(r['n'])==len(cut)
        n+=1;items[k[:-1]]=cut
    assert n+1==len(off) and set(items)=={k[:-1] for k in q}
    return items
def track(sc,r):
    if sc=='scan97':return True
    return r['direction']=='A' and r['source']=='True' and r['click']=='0' and int(r['idx']) in {'bonsai':[0,4,5],'truck':[5,7],'horse':[0]}.get(sc,[])
def run_scene(sc,t,new,ref,old):
    Q=cases(r for r in new if r['scene']==sc and r['teacher']==t)
    B=cases(r for r in ref if r['scene']==sc and r['teacher']==t)
    assert Q.keys()==B.keys()
    ids=ids_for(sc,t,Z,tag,Q);base=ids_for(sc,t,V,'W13',B)
    addr=Z/f'ply/{sc}/{t}.ply';src=V/f'ply/{sc}/{t}.ply'
    md=json.loads(src.with_suffix('.json').read_text())
    assert hashlib.sha256(addr.read_bytes()).hexdigest()==md['ply_sha']
    path=RUN/'scenes'/sc
    root=Path(json.loads((path/'config.json').read_text())['workspace'])
    cameras=read_cameras_binary(root/'cameras.bin');views=read_images_binary(root/'images.bin')
    view={}
    for im in views.values():
        c=cameras[im.camera_id]
        view[str(int(Path(im.name).stem))]=(im.name,int(c.width),int(c.height),c.params,im.qvec2rotmat(),im.tvec)
    pipe=SimpleNamespace(compute_cov3D_python=False,depth_ratio=0.,debug=False)
    model=from_ply(addr,3)
    n=len(model._xyz);bg=torch.zeros(3,device='cuda');color=torch.zeros(n,3,device='cuda')
    rows=[]
    for v in sorted({k[-1]for k in Q}):
        camera=mkcam(root,view[v])
        # Pose-specific maps in the actual old bundle. Newly generated, verified
        # release maps take precedence whenever the V14 bundle is available.
        hit=picks(sc,v,t if '_'in t else tag+'_'+t,path,None,V)
        if not dry and (Z/'ray/boot12.js').is_file():
            q=picks(sc,v,tag+'_'+t,path,None,Z)
            assert np.array_equal(q,hit)
        geom={}
        for k,r in Q.items():
            if k[-1]!=v:continue
            idx=r['idx'];loc=f"{sc}_{idx}_{v}.npz"
            if idx not in geom:
                with np.load(RUN/'rbf/evaluation'/loc) as data:gt=data['gt'].astype(bool)
                e=edges(gt);geom[idx]=(gt,[*e,widen(e[0])])
            gt,bound=geom[idx]
            assert hit.shape==gt.shape
            assert B[k]['picked']==r['picked']
            if r['source']=='True':assert int(r['picked'])==int(hit[int(r['y']),int(r['x'])])
            chosen=ids[k[:-1]]
            color.zero_()
            if len(chosen):color[torch.as_tensor(chosen,dtype=torch.long,device='cuda'),0]=1
            if track(sc,r):
                a=base[k[:-1]]
                if len(a):color[torch.as_tensor(a,dtype=torch.long,device='cuda'),1]=1
            value=(render(camera,model,pipe,bg,override_color=color)['render']>=.5).cpu().numpy()
            pred=value[0]; val=metrics(pred,gt,bound)
            for f in ('iou','precision','recall','px','gt_px','fp','fn'):
                assert abs(val[f]-float(r[f]))<1e-10,(k,f,r[f],val[f])
            if 'biou' in r:assert abs(float(r['biou'])-val['biou02'])<1e-10
            flags=np.zeros(n+1,bool);flags[chosen]=True
            ui=flags[hit];probe=metrics(ui,gt,bound)
            uiinfo={'ui_'+f:q for f,q in probe.items() if f not in ('gt_px','gt_edge_len')}
            uiinfo.update(ui_vs_alpha=iou(pred,ui),ui_only=np.count_nonzero(ui&~pred),alpha_only=np.count_nonzero(pred&~ui))
            fields={x:r[x]for x in ('scene','direction','idx','click','src','x','y','view','source','name','size')}
            info=dict(**fields,method=tag+'_'+t,mode=tag+'_'+t,seed=r['picked'],N=n,n=len(chosen),width=gt.shape[1],height=gt.shape[0],**val,**uiinfo)
            rows.append(info)
            if dry:
                assert all(abs(float(old[t][k][f])-info[f])<1.e-10 for f in (*val,*uiinfo))
            if track(sc,r):
                assert abs(iou(value[1],gt)-float(B[k]['iou']))<1.e-10
                with np.load(RUN/'adaptive/masks/guided'/loc)as data:prior=data['guarded']
                np.savez_compressed(temp/f'{sc}_{idx}_{v}_{t}.npz',gt=gt,guarded=prior,V13=value[1],current=pred,ui=ui,x=int(r['x']),y=int(r['y']),src=int(r['src']),name=r['name'])
        del camera
    del model,bg,color; gc.collect();torch.cuda.empty_cache()
    print(sc,t,len(rows),flush=True)
    return rows
def report(df):
    f=df.direction.eq('A')
    valid=f & df.source & df['size'].ne('dtu')
    groups={'center':valid&df['click'].eq(0),'A5':valid,'A5_small':valid&df['size'].eq('small'),'A5_large':valid&df['size'].eq('large'),
            'A2B5':f&~df.source&df['size'].ne('dtu'),'scan24':df.scene.eq('scan24'),'scan97':df.scene.eq('scan97')}
    for v in [23,43,1,14]:groups[f'scan97/{v}']=df.scene.eq('scan97')&df.view.eq(v)
    for sc,idx in [('bonsai',0),('bonsai',4),('bonsai',5),('truck',5),('truck',7),('horse',0)]:
        mask=valid&df.scene.eq(sc)&df.idx.eq(idx)
        groups[sc+'/'+str(idx)]=mask
        groups[sc+'/'+str(idx)+'/center']=mask&df['click'].eq(0)
    summary=[]
    for group,keep in groups.items():
        a=df[keep].groupby('method')
        rec=a[list(df.columns[df.columns.get_loc('iou'):])].mean()
        rec.insert(0,'count',a.size());rec.insert(0,'group',group)
        summary.append(rec)
    a=pd.concat(summary).reset_index()
    a.to_csv(out/'history14_paired.csv',index=False,encoding='utf-8-sig')
    pts=df[valid].groupby(['scene','idx','name','size','method'])[list(df.columns[df.columns.get_loc('iou'):])].mean()
    pts.reset_index().to_csv(out/'history14_paired_objects.csv',index=False,encoding='utf-8-sig')
    print(a[a.group.isin(['A5','A5_large','scan97'])&~a.method.isin(['pulse_gate','check','W12_sam1','W12_sam2'])][['method','group','iou','biou02','boundary_f2','ui_iou','ui_boundary_f2']].round(4).to_string(index=False),flush=True)
@torch.no_grad()
def main():
    d=setup_device();torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(0).total_memory)
    new=read(Z/f'metrics/p11_{tag}_views.csv')
    ref=read(V/'metrics/p11_W13_views.csv')
    assert len([x for x in new if x['teacher']in ('sam1','sam2')])==1522
    raw=read(HERE/'history14_raw.csv')
    old={t:cases(r for r in raw if r['method']=='W13_'+t)for t in ('sam1','sam2')}
    records=[]
    for sc in ('scan97','bonsai','truck','horse','garden','room','lounge','scan24'):
        for t in old:records+=run_scene(sc,t,new,ref,old)
    assert len(records)==1522
    if dry:
        for r in records:r['method']=r['mode']=r['method'].replace('W13','REPLAY')
    write(out/'history14_deploy.csv',records)
    report(pd.concat([pd.read_csv(HERE/'history14_raw.csv'),pd.read_csv(out/'history14_deploy.csv')],ignore_index=True))
if __name__=='__main__':main()

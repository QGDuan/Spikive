"""Diagnostic only: estimate the drift of one photogrammetry gauge relative to another.
The query is an official camera in a known world frame. Use only training poses as anchors.
No photos, reference poses of held views, segmentation or optimized hyperparameters enter predict().
"""
from official_views import *
from cameras32 import centers,predict
def pose(s):
    d=read(L/'align'/s/'camera.json')
    queries={j:d['cameras'][str(j)]for j in d['held']+d['unused']}
    archived=read(N/'accurate'/s/'input.json')['cameras']
    assert set(d['fit_train'])<=set(map(int,archived))
    def records(src):return {i:src[str(i)]for i in d['fit_train']}
    ids=records(archived)
    assert all(v['extrinsic']=='world'for v in ids.values())
    return predict(ids,records(d['cameras']),queries)
@torch.no_grad()
def audit(s):
    target=D/s/'transfer.json'
    if target.exists():return
    pred=pose(s)
    verify=read(D/s/'views.json')
    rows=[]
    matched={r['view']:r for r in verify if r['stage']=='accurate' and r['pose']=='official_sim3'}
    assert set(matched)==set(pred)
    m=Scene(N/'accurate'/s/'sam2.ply')
    for idx,(img,org,known) in photos(s):
        p=pred[idx];g=matched[idx]
        assert g['rgb_sha']==sha(img) and g['file']==org['raw_name']
        fixed=dict(org,R=p['R'],T=p['T'])
        y,a=m.render(setting(fixed,3));f=frame(y,image(img),a)
        R,C=centers([org,fixed,known])
        errors=Rotation.from_matrix(R[:2]@R[2].T).magnitude()*180/np.pi
        dist=np.linalg.norm(C[:2]-C[2],axis=1)
        rows.append(dict(scene=s,group=g['group'],view=idx,split=g['split'],source=g['psnr'],transfer=f['psnr'],
            registered=next(v['psnr']for v in verify if v['stage']=='accurate'and v['pose']=='registered'and v['view']==idx),
            source_ssim=g['ssim'],transfer_ssim=f['ssim'],angle=errors[0],remaining_angle=errors[1],distance=dist[0],remaining_distance=dist[1]))
    write(target,dict(views=rows,estimates=pred))
    print(s,pd.DataFrame(rows).query("split=='held'")[['source','transfer','registered']].mean().round(2).to_dict(),flush=True)
def summary():
    f=pd.DataFrame([v for s in scenes for v in read(D/s/'transfer.json')['views']])
    assert len(f)==85 and not f.duplicated(['scene','view']).any()
    f.to_csv(D/'transfer.csv',index=False)
    f.groupby(['split','group','scene']).mean(numeric_only=True).drop(columns='view').to_csv(D/'transfer_scene.csv')
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.cuda.set_per_process_memory_fraction(.12)
    wait=scenes.copy()
    while wait:
        for s in wait.copy():
            if (D/s/'views.json').is_file():
                audit(s);torch.cuda.empty_cache();wait.remove(s)
        if '--follow'not in sys.argv:break
        if wait:time.sleep(7)
    if not wait:summary()

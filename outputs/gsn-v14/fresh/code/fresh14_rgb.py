"""Evaluate sealed Chromium outputs by the original RGB alpha renderer, never sending GT to inference."""
import os,sys,json,tempfile,gc
from pathlib import Path
import numpy as np
from fresh14_sample import ROOT,HIST,N,OUT,MASKS,SCENES,TEACHERS,sha,csvread,table,create
assert os.getenv('GSN10_LINEAR')=='0'
import g10_eval as v
import torch
from g10_eval import ev,g
from fresh14_boundary import measure
TMP=Path('/dev/shm/gsn14/fresh')
assert v.project.__module__=='g10_eval'
def run_scene(S,sc,docs,web,positions,tag,folder,plan,examples):
    bands={}
    meta=ev._prepare(sc,folder,[])
    R=S.Renderer(folder)
    import non_diff_mechanism
    assert str(S.RUN/'corrected')in non_diff_mechanism._C.__file__
    n=len(R.rgb);assert n==meta['n']
    labels=list(S.ground_truth(S.RUN/'scenes'/sc,R))
    for j,(name,size,env,views) in enumerate(labels):
        row=docs[sc,j]
        for view,(gt,neg) in views.items():
            with np.load(MASKS/f'{sc}_{j}_{view}.npz')as z:assert np.array_equal(gt,z['gt'])
            if view==row['src']:assert sha(gt.tobytes())==row['gt_sha']
    ref=[r for r in positions if r['scene']==sc]
    rows=[]
    for teacher in TEACHERS:
        entry=web[sc,teacher]
        assert n==entry['n']
        b=(TMP/tag/f'{sc}_{teacher}.bin').read_bytes()
        assert sha(b)==entry['result']
        raw=np.frombuffer(b,'<i4').copy()
        offset=0;groups=[];qs=[]
        assert len(entry['items'])==len(ref)==len(labels)*N
        for query,obs in zip(ref,entry['items']):
            assert [obs['view'],obs['x'],obs['y']]==[query['src'],query['x'],query['y']]
            ids=raw[offset:offset+obs['n']];offset+=obs['n']
            assert sha(ids.tobytes())==obs['sha']
            assert (obs['seed']==-1 and not len(ids))or ids[0]==obs['seed']
            groups.append(ids)
            qs.append(dict(scene=sc,src=query['src'],idx=query['idx'],direction='A',click=query['draw']+1,seed=obs['seed']))
        assert len(raw)==offset
        pred=ev.checked_predictions({tag:groups},qs,n)
        model=HIST/f'ply/{sc}/{teacher}.ply'
        stamp=json.loads(model.with_suffix('.json').read_text())
        assert stamp['ply_sha']==entry['ply'] and stamp['feature_sha']==entry['feature']
        pts=np.memmap(model,dtype='<f4',mode='r',offset=stamp['header'],shape=(n,110))
        assert v.sha(pts[:,:61])==stamp['geometry_sha']
        assert v.sha(pts[:,61:93])==entry['feature']
        assert sha(model.read_bytes())==entry['ply']
        R.m._opacity.copy_(torch.from_numpy(pts[:,54:55].copy()))
        g.install(R.m,dict(xyz=pts[:,:3].copy(),scale=pts[:,55:57].copy(),
                           quat=pts[:,57:61].copy(),dc=pts[:,6:9].copy().reshape(-1,1,3)))
        checks=json.loads((v.H/f'models/general10/proof/{sc}_safe_{teacher}_alpha.json').read_text())
        assert checks['geometry']==stamp['geometry_sha']
        alpha={int(k):value for k,value in checks['views'].items()}
        out,bitsets=v.project(R,labels,[dict(q,click=0)for q in qs],pred,alpha)
        assert bitsets.keys()==out.keys()
        for (_,i,view),stat in out.items():
            obs=entry['items'][i];q=ref[i];name,size,env,views=labels[q['idx']]
            row=dict(teacher=teacher,revision=tag,**q,target=name,size=size,env=env,
                     view=view,source=int(view==q['src']),picked=obs['seed'],n=obs['n'],
                     id_sha=obs['sha'],ms=obs['ms'],pulse=obs['pulse'],**stat)
            assert abs(float(row['iou'])-(stat['gt_px']-stat['fn'])/(stat['gt_px']+stat['fp']))<1.e-12
            measure(row,views[view][0],bitsets[tag,i,view],bands,examples,plan)
            rows.append(row)
        R.cam.clear()
    print(sc,'projections',len(rows),flush=True)
    return rows

def main(rev):
    assert rev in ('12','13','14','14A','14B','14C','14D','14E','14F')
    tag='V'+rev
    create()
    plan=json.loads((OUT/'fresh14_plan.json').read_text())
    positions=[{k:int(v)if k!='scene' else v for k,v in q.items()} for q in csvread(OUT/'fresh14_rays.csv')]
    docs={(d['scene'],d['idx']):d for d in plan['targets']}
    webdata=json.loads((OUT/f'fresh14_web_{tag}.json').read_text())
    assert webdata['lock']['rays']==plan['ray_sha']
    web={(r['scene'],r['teacher']):r for r in webdata['replays']}
    assert len(web)==32
    assert webdata['hash']==(ROOT/'logs'/(tag+'.lock')).read_text().strip()
    if rev in ('12','13'):
        archived=csvread(ROOT.parents[1]/f'gsn-v{rev}/metrics/p11_W{rev}_views.csv')
        old={(r['scene'],r['teacher']):r for r in archived if r['source']=='True' and r['click']=='0' and r['direction']=='A' and r['idx']=='0'}
        assert len(old)==32
        for k,entry in web.items():
            q=entry['control'];r=old[k]
            assert q['sha']==r['sha256'] and q['seed']==int(r['picked']),k
    ev.TMP=TMP
    S=ev._runtime()
    torch.cuda.set_per_process_memory_fraction(2200*2**20/torch.cuda.get_device_properties(0).total_memory)
    rows=[]
    examples={}
    with torch.no_grad():
        for sc in SCENES:
            with tempfile.TemporaryDirectory(dir=TMP) as d:rows.extend(run_scene(S,sc,docs,web,positions,tag,Path(d),plan,examples))
            gc.collect();torch.cuda.empty_cache()
    assert len(rows)==452*N and sum(r['source']for r in rows)==240*N
    assert len(examples)==32
    np.savez_compressed(OUT/f'example_masks_{tag}.npz',**examples)
    (OUT/f'fresh14_{tag}_views.csv').write_bytes(table(rows))
    print(tag,'records',len(rows),'peak GPU MiB',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main(sys.argv[1])

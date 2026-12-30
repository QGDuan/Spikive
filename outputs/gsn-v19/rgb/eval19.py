"""Read back canonical exports. Evaluation has no fitting or checkpoint selection."""
from export19 import *
from heads19 import decode_heads
import high19
from cold19 import DEST,cold_model,cold_views,cold_files,SCENES as SC
METRICS=['psnr','ssim','mae','edge_mae','alpha','coverage']
def before_eval():
    check()
    cl=json.loads((DEST/'lock.json').read_text())
    assert cl['files']==cold_files() and cl['main']=='R19'
    return dict(sealed=stamp(),eval_sha=sha((ROOT19/'eval19.py').read_bytes()),
      export_sha=sha((ROOT19/'export19.py').read_bytes()),renderer_sha=sha((ROOT19/'render19.py').read_bytes()),
      protocols={p:sha((ROOT19/p).read_bytes())for p in ['lock_heads.json','lock_dc.json','cold/lock.json']},
      main='R19',native='D19',cold='R19',base='R18',
      report='macro over views, teachers, scenes. 30,000 paired scene resamples. Secondary merge room and lounge. No scene- or teacher-specific winner.')
def values(z,a,gt,d):
    return torch.cat((view(z,gt,d),torch.stack([a.mean(),(a>=.5).float().mean()])))
def result(s,t,v,arm,n,y,a,d):
    return dict(scene=s,teacher=t,view=v,stage=arm,points=n,**dict(zip(METRICS,values(y,a,d.gt[v],d).tolist())))
def compare(rec,ref):
    diffs={k:abs(rec[k]-float(ref[k]))for k in METRICS}
    assert diffs['psnr']<1e-4 and max(v for k,v in diffs.items()if k!='psnr')<2e-6,(rec,diffs)
    return diffs
def picture(s,v,images,prefix):
    uu=[images[k]for k in ['reference','base','R19','B19','O19']]
    np.savez(R/f'{prefix}_{s}.npz',scene=s,view=v,images=torch.stack(uu).permute(0,2,3,1).contiguous().cpu().numpy())
@torch.no_grad()
def scene(s,t,d,base,rows,audit,replay):
    tic=time.monotonic()
    b=bundle(s,t)
    assert not d.train and not set(d.held)&set(b.ref['train'])
    nets=decode_heads(b.weights)
    n=len(b.x)
    photos=cameras(s)[5]
    with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:
        path,record=materialize(b,Path(tmp),'R19')
        m,fast,arm=load_native(path)
        assert arm=='R19' and digest(b.h,matrix(b.x,m))==b.ref['base_sha']
        assert all(torch.equal(f,g)for f,g in zip(fast.parameters(),nets['R19'].parameters()))
    old_alpha={}
    selected=d.held[len(d.held)//2]
    for v in d.held:
        z,a,x=high19.ray(m,d,v)
        old_alpha[v]=a.contiguous().clone()
        item=result(s,t,v,'R18',n,z,a,d)
        errors=compare(item,base[s,t,v])
        replay.append(dict(scene=s,teacher=t,view=v,alpha_sha=sha(a.cpu().numpy()),prior=int(photos[v]['prior']),**errors))
        rows.append(item)
        imgs={'reference':d.gt[v],'base':z}
        for k,mode in HEADS.items():
            y=(z+a*high19.predict(nets[k],x[None].contiguous(memory_format=torch.channels_last),mode)[0]).clamp(0,1)
            if k=='R19' or v==d.held[0]:
                fast_y,al=render_with_head(d.cam[v],m,d.pipe,d.bg,fast if k=='R19'else nets[k],k)
                assert torch.equal(fast_y,y) and torch.equal(al,a), (s,t,v,k,float((fast_y-y).abs().max()))
            assert not ((a==0)&(y!=z)).any()
            rows.append(result(s,t,v,k,n,y,a,d));imgs[k]=y
        if v==selected and t=='sam1':picture(s,v,imgs,'main')
    audit.append(dict(scene=s,teacher=t,arm='R19',n=n,views=len(d.held),ply_sha=b.ref['base_sha'],feature_sha=b.ref['feature_sha'],
        parent_sha=b.ref['parent_sha'],head_sha=record['head_sha'],native_columns='unchanged',alpha_equal=True))
    for arm in DC_ARMS:
        with tempfile.TemporaryDirectory(dir=R/'tmp')as tmp:
            path,info=materialize(b,Path(tmp),arm)
            new,head,k=load_native(path)
            assert k==arm and head is None
            assert all(torch.equal(getattr(m,f),getattr(new,f))for f in ('_xyz','_scaling','_rotation','_opacity','_semantic','_snn_sh_weights','_snn_thresholds','_features_rest'))
            assert digest(b.h,matrix(b.x,new))==info['ply_sha']
            for v in d.held:
                p=render(d.cam[v],new,d.pipe,d.bg)
                assert torch.equal(p['rend_alpha'],old_alpha[v])
                rows.append(result(s,t,v,arm,n,p['render'],p['rend_alpha'],d))
            audit.append(dict(scene=s,teacher=t,arm=arm,n=n,views=len(d.held),ply_sha=info['ply_sha'],feature_sha=info['feature_sha'],
                parent_sha=info['parent_sha'],head_sha='',native_columns='DC only',alpha_equal=True))
            del new
    print(s,t,n,'exports ok, R19 portable render exact',len(d.held),round(time.monotonic()-tic,3),flush=True)
def main_eval():
    rows=[];audit=[];replay=[]
    archived=read(prev.BASE/'metrics/views.csv')
    baseline={(r['scene'],r['teacher'],int(r['view'])):r for r in archived if r['stage']=='R18'}
    assert len(baseline)==172
    for s in SCENES:
        d=trace19(s,test=True)
        for t in FIELDS:
            scene(s,t,d,baseline,rows,audit,replay);gc.collect();torch.cuda.empty_cache()
        del d;gc.collect();torch.cuda.empty_cache()
        dump(MET/'measured.csv',rows);dump(MET/'export_audit.csv',audit);dump(MET/'repeat.csv',replay)
    assert len(audit)==128 and len(replay)==172 and len(rows)==172*8
@torch.no_grad()
def cold_eval():
    before={(r['scene'],int(r['view'])):r for r in read(T/'metrics/r10_cold_views.csv')if r['step']=='8140'}
    assert len(before)==49
    models={s:decode_heads((DEST/'models'/(s+'.npz')).read_bytes())for s in SCENES}
    rows=[];control=[]
    env=lambda s:'indoor_pair'if s in ('room','lounge')else s
    for s in SCENES:
        m,ref=cold_model(s)
        d=cold_views(s,True)
        assert not d.train and not set(ref['train'])&set(d.held)
        ext=[ss for ss in SCENES if env(ss)!=env(s)]
        for v in d.held:
            z,a,x=high19.ray(m,d,v)
            ix=x[None].contiguous(memory_format=torch.channels_last)
            sample=result(s,'cold',v,'V10_8140',ref['n'],z,a,d)
            err=compare(sample,before[s,v])
            assert sha(a.cpu().numpy())==before[s,v]['alpha_sha']
            rows.append(sample)
            control.append(dict(scene=s,view=v,alpha_sha=before[s,v]['alpha_sha'],external_envs=' '.join(ext),**err))
            imgs={'reference':d.gt[v],'base':z}
            for arm,mode in HEADS.items():
                y=(z+a*high19.predict(models[s][arm],ix,mode)[0]).clamp(0,1)
                rows.append(result(s,'cold',v,arm,ref['n'],y,a,d));imgs[arm]=y
            q=torch.stack([high19.predict(models[ss]['R19'],ix,'rgb')[0]for ss in ext]).mean(0)
            rows.append(result(s,'cold',v,'LeaveOut',ref['n'],(z+a*q).clamp(0,1),a,d))
            if v==d.held[len(d.held)//2]:picture(s,v,imgs,'cold')
        print('cold ok',s,len(d.held),flush=True)
        del d,m;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==49*6
    dump(DEST/'views.csv',rows);dump(DEST/'repeat.csv',control)
if __name__=='__main__':
    plan=before_eval()
    signed=ROOT19/'eval_lock.json'
    if signed.exists():
        old=json.loads(signed.read_text())
        assert all(plan[k]==v for k,v in old.items() if k!='sealed')
    else: write(signed,json.dumps(plan,indent=1).encode())
    driver=init19()
    print('locked',plan,flush=True)
    if '--cold-only'not in sys.argv: main_eval()
    cold_eval()
    print('measured',stamp(),torch.cuda.max_memory_reserved()/2**20,flush=True)

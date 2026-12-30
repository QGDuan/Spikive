"""Independent CPU checks of memberships, projected masks and reductions."""
from pathlib import Path
import json,sys,os,subprocess,tempfile,csv
import numpy as np,pandas as pd
from analysis import CACHE,B,R,RENAME,members as load_members,PAIRS,verify,collect,points,summary,J,T,M,read,hd,save,kitchen,ARMS
from contextlib import ExitStack
from hashlib import sha256
def sha(x):return sha256(np.ascontiguousarray(x)).hexdigest()
ROOTS={'main':T/'judge','confirm':T/'judge/confirm','clock':T/'timejudge'}
def area(x):return int(np.unpackbits(x).sum())
def body_signal(arms,data,out):
    # Source-prompt references for both parts of the can must be observed in this target camera.
    z=data[(data.scene=='d_kitchen')&data.arm.isin(arms)]
    parts=[]
    for (b,view),rows in z.groupby(['batch','view']):
        with np.load(ROOTS[b]/f'references/d_kitchen_{view}.npz')as ref,ExitStack()as stack:
            cache={a:stack.enter_context(np.load(CACHE[a]/'d_kitchen.npz'))for a in arms}
            def teacher(r):
                q=ref[f'{r.x}_{r.y}'][r.k]
                assert sha(q)==r.ref
                return q
            pair={}
            for r in rows[(rows.arm=='V0.0')&(rows.source==1)].itertuples(index=False):
                role=kitchen(r.name)
                if role not in ('cap','body'):continue
                assert role not in pair
                pair[role]=teacher(r)
            if len(pair)!=2:continue
            cap,body=pair['cap'],pair['body']
            both=area(cap&body)/max(1,area(cap|body))
            for r in rows.itertuples(index=False):
                role=kitchen(r.name)
                if role not in ('cap','body'):continue
                truth=teacher(r)
                pred=cache[r.arm][r.mask]
                error=pred&~truth
                on_body=area(error&body&~cap)
                on_cap=area(error&cap)
                elsewhere=area(error&~(body|cap))
                assert on_body+on_cap+elsewhere==r.fp
                parts.append(dict(batch=b,i=r.i,view=view,mode=r.mode,role=role,arm=r.arm,cap_body_iou=both,fp=r.fp,on_body=on_body,on_cap=on_cap,elsewhere=elsewhere,body_area=area(body&~cap),body_frac=on_body/max(1,area(body&~cap))))
    df=pd.DataFrame(parts)
    keys=['arm','mode','role']
    tab=df.groupby(keys)[['fp','on_body','on_cap','elsewhere','body_area']].sum()
    tab['n']=df.groupby(keys).size()
    tab['body_frac']=df.groupby(keys).body_frac.mean()
    save(df,out,'parts.csv');save(tab.reset_index(),out,'parts_summary.csv')
def trial(arms,df,out):
    p=points(df); old=p[(p.arm==arms[0])&(p['mode']=='cross')].set_index(['batch','scene','i']).sort_index()
    metrics=['iou','precision','recall']
    if len(arms)==4:
        rows=[]
        for ia,ih in PAIRS:
            a,h=arms[ia],arms[ih]
            lo=p[(p.arm==h)&(p['mode']=='cross')].set_index(['batch','scene','i']).sort_index()
            hi=p[(p.arm==a)&(p['mode']=='cross')].set_index(['batch','scene','i']).sort_index()
            assert lo.index.equals(hi.index) and old.index.equals(hi.index)
            d=hi[metrics]-lo[metrics]
            for sub in ('all','large','medium','small','cap','body'):
                ix=(pd.Series(True,index=hi.index) if sub=='all' else hi['part']==sub if sub in ('cap','body')else hi['size']==sub)
                for m in metrics:
                    x=d.loc[ix,m]
                    rows.append(dict(arm=a,baseline=h,subset=sub,metric=m,n=len(x),up=(x>1.e-9).sum(),down=(x< -1.e-9).sum(),equal=(x.abs()<=1.e-9).sum(),same_members=int((hi.member==lo.member)[ix].sum()),zero_recovered=int(((hi[m]>0)&(lo[m]==0))[ix].sum()),zero_new=int(((hi[m]==0)&(lo[m]>0))[ix].sum())))
        save(pd.DataFrame(rows),out,'point_counts.csv')
    for sub in ('summary','scene','points')+(()if len(arms)==3 else('effects',)):
        u=pd.read_csv((J/'baseline'if len(arms)==3 else J)/(sub+'.csv'))
        if sub=='summary':
            for a in arms:
                for b in ('main','confirm','clock','pooled'):
                    # Raw view sums are not scene weights. Reconstruct two-stage means independently.
                    x=df[(df.arm==a)&(df.source==0)]
                    if b!='pooled':x=x[x.batch==b]
                    for subset in ('all','small','medium','large','extended','original','cap','body'):
                        q=x
                        if subset in ('small','medium','large'):q=x[x['size']==subset]
                        if subset in ('extended','original'):q=x[x.cluster==subset]
                        if subset in ('cap','body'):q=x[x.name.map(kitchen)==subset]
                        point=q.groupby(['scene','batch','i'])[metrics].mean()
                        means=point.groupby(level='scene').mean().mean().values
                        result=u[(u.arm==a)&(u.batch==b)&(u.subset==subset)&(u['mode']=='cross')]
                        assert len(result)==1 and len(q)==result.views.iloc[0] and len(point)==result.clicks.iloc[0]
                        assert np.allclose(result[metrics].values[0],means,rtol=0,atol=1.e-10)
        assert len(u)>0
def check(arms,out):
    for n in ('baseline','protocol','add','data'):
        subprocess.run(['sha256sum','--quiet','-c',n+'.sha256'],check=True,cwd=B)
    assert hd(B/'evidence.sha256')=='9a07b462f58365b0a042a826616c743d86da858aa530ad4f77d4ed5c22b4a2c6'
    subprocess.run(['sha256sum','--quiet','-c','evidence.sha256','projection_cache.sha256'],check=True,cwd=B)
    df=collect(arms)
    overlap=[];cnt=0
    for s,y in df.groupby('scene'):
        bind=read(B/'base'/f'{s}.json')
        inp=read(B.parent/'inputs'/f'{s}.json')
        rows=y[(y.arm=='V0.0')&(y.source==1)]
        assert inp['xyz']==bind['binding']['xyz'] and inp['n']==bind['n']
        anchors=set(inp['anchors']);cams=set(i['view']for i in inp['cameras'])
        assert len(anchors)==32 and len(cams)==15
        rec=dict(scene=s,n=bind['n'],seeds=len(anchors),training=len(cams),heldout=y['view'].nunique(),test_sources=len(rows),test_views=int(len(y)/len(arms)),seed_overlap=len(anchors&set(rows.seed)),camera_number_overlap=len(cams&set(y['view'])))
        overlap.append(rec)
        assert rec['seed_overlap']==rec['camera_number_overlap']==0
        with ExitStack() as stack:
            cache={a:stack.enter_context(np.load(CACHE[a]/(s+'.npz')))for a in arms}
            for b,bs in y.groupby('batch'):
                seeds=read(B/'seeds'/f'{b}.json')[s]
                inputs=load_members(b,s,arms)
                assert set(inputs)==set(arms)
                for v,subset in bs.groupby('view'):
                    with np.load(ROOTS[b]/f'references/{s}_{v}.npz') as ref:
                        for r in subset.itertuples(index=False):
                            n=r.width*r.height
                            assert seeds[r.i]==r.used_seed==r.seed
                            members=inputs[r.arm][r.i]
                            assert sha(members)==r.member and area(members)==r.selected
                            assert (members[r.seed//8]>>(7-r.seed%8))&1
                            tag=r.arm
                            pred=cache[tag][r.mask];vis=cache[tag][r.visible]
                            truth=ref[f'{r.x}_{r.y}'][r.k]
                            assert sha(pred)==r.mask and sha(vis)==r.visible and sha(truth)==r.ref
                            assert len(pred)==(n+7)//8 and not (pred&~vis).any()
                            assert r.tp==area(pred&truth) and r.fp==area(pred&~truth) and r.fn==area(truth&~pred)
                            assert r.area==area(truth) and r.uncovered==area(truth&~vis)
                            assert int(np.argmax([r.quality_0,r.quality_1,r.quality_2]))==r.k
                            cnt+=1
    assert cnt==1246*len(arms)
    save(pd.DataFrame(overlap),out,'overlap.csv')
    print('members, physical identities, masks, coverage, TP/FP/FN and quality scores',cnt,flush=True)
    body_signal(arms,df,out);trial(arms,df,out)
    print('point, scene and summary checks PASS',flush=True)
if __name__=='__main__':
    partial='--baseline'in sys.argv
    out=J/'baseline' if partial else J
    if '--out' in sys.argv:out=Path(sys.argv[sys.argv.index('--out')+1])
    check(ARMS[:3] if partial else ARMS,out)

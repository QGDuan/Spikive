"""Compare the archived V11 release and check browser/JS parity for the new release."""
from r4_eval import *
import subprocess,tempfile
def compare(tags):
    old=table(LOG/'s11_W11symmetric_official.csv')
    combined=[];detail=[]
    for tag in tags:
        base='W11symmetric'if tag[0]=='W'else 'U0symmetric'
        prev={(r['teacher'],r['scene'],r['idx']):r for r in old if r['graph']==base and r['method']=='release'}
        now={(r['teacher'],r['scene'],r['idx']):r for r in table(LOG/f'r4_{tag}_clicks.csv') if r['method']=='release'}
        assert len(prev)==len(now)==240 and set(prev)==set(now)
        paired=[]
        for k,v in now.items():
            p=prev[k]
            assert p['expected']==v['expected'] and p['name']==v['name']
            before,after=int(p['rank']),int(v['rank'])
            paired.append(dict(teacher=k[0],scene=k[1],idx=k[2],name=p['name'],expected=v['expected'],previous=base,current=tag,
                old_pred=p['pred'],new_pred=v['prediction'],old_rank=before,new_rank=after,old_count=int(p['n']),new_count=int(v['count'])))
        detail.extend(paired)
        for t in (*TE,'all'):
            for sc in ['all','without_scan24',*SC]:
                q=[r for r in paired if r['expected'] and (t=='all' or t==r['teacher']) and
                        (sc=='all'or sc==r['scene'] or (sc=='without_scan24'and r['scene']!='scan24'))]
                row=dict(teacher=t,scene=sc,previous=base,current=tag,n=len(q))
                for mode in ('old','new'):
                    for kk in (1,3,5):
                        row[f'{mode}_top{kk}']=sum(0<a[mode+'_rank']<=kk for a in q)
                row.update(gain=sum(a['old_rank']!=1 and a['new_rank']==1 for a in q),loss=sum(a['old_rank']==1 and a['new_rank']!=1 for a in q))
                assert row['new_top1']-row['old_top1']==row['gain']-row['loss']
                combined.append(row)
    csvout(LOG/'r4_paired_clicks.csv',detail)
    csvout(LOG/'r4_paired_summary.csv',combined)
    for row in combined:
        if row['teacher']=='all' and row['scene']in ('all','without_scan24'):print(row)
def published(tag):
    # V10-WZ offered an actual class prediction only for RADIO v3-B.
    old=table(R.parent/'gsn-v10/metrics/web10_semantic.csv')
    current=[r for r in table(LOG/f'r4_{tag}_clicks.csv') if r['method']=='release']
    paired=[];summary=[]
    for t in TE:
        for q in old:
            a=next(r for r in current if r['teacher']==t and r['scene']==q['scene']and r['idx']==q['idx'])
            assert q['expected']==a['expected'] and q['name']==a['name']
            paired.append(dict(teacher=t,scene=a['scene'],idx=a['idx'],name=a['name'],expected=a['expected'],
               old_pred=q['predicted']if t=='radio'else '',new_pred=a['prediction'],
               old_rank_at5=int(q['rank_at_5']or 0)if t=='radio'else '',new_rank=int(a['rank'])))
        for sc in ['all','without_scan24',*SC]:
            q=[r for r in paired if r['teacher']==t and r['expected'] and
                    (sc=='all'or sc==r['scene'] or (sc=='without_scan24'and r['scene']!='scan24'))]
            row=dict(teacher=t,scene=sc,previous='WZ',current=tag,n=len(q))
            for k in (1,3,5):
                row[f'old_top{k}']=sum(0<a['old_rank_at5']<=k for a in q)if t=='radio'else ''
                row[f'new_top{k}']=sum(0<a['new_rank']<=k for a in q)
            if t=='radio':
                row['gain']=sum(a['old_rank_at5']!=1 and a['new_rank']==1 for a in q)
                row['loss']=sum(a['old_rank_at5']==1 and a['new_rank']!=1 for a in q)
            else:row.update(gain='',loss='')
            summary.append(row)
    assert len(paired)==240 and len(summary)==40
    csvout(LOG/'r4_public_clicks.csv',paired)
    csvout(LOG/'r4_public_summary.csv',summary)
    print('Previous public',next(r for r in summary if r['scene']=='all'and r['teacher']=='radio'))
def browser(tag,src):
    payload=read(src)
    assert len(payload['records'])==272 and not payload['errors']
    active=[r for r in payload['records'] if r['idx']!='free']
    q={(r['teacher'],r['scene'],int(r['idx'])):r for r in table(LOG/f'r4_{tag}_clicks.csv') if r['method']=='release'}
    assert len(active)==len(q)==240
    index=read(out/'index.json');rows=[]
    for r in active:
        k=r['teacher'],r['scene'],int(r['idx'])
        p=q.pop(k)
        cfg=index[r['scene']+'-'+r['teacher']]
        err=abs(float(p['cosine'])-r['top'][0]['cos'])
        rows.append(dict(scene=k[1],teacher=k[0],idx=k[2],browser_count=r['count'],reference_count=p['count'],browser_seen=r['support'],reference_seen=p['seen'],
                        browser_pred=r['top'][0]['key'],reference_pred=p['predicted'],rank=p['rank'],target=p['target'],semantic_ms=r['semMs'],cosine_abs_error=err,
                        same_ply=int(cfg['plySha']==r['pid']==r['stamp'])))
    assert not q
    csvout(LOG/f'r4_{tag}_browser.csv',rows)
    report=dict(paired=len(rows),same_counts=sum(r['browser_count']==int(r['reference_count']) for r in rows),
        same_support=sum(r['browser_seen']==int(r['reference_seen'])for r in rows),same_top1=sum(r['browser_pred']==int(r['reference_pred'])for r in rows),
        same_source=sum(r['same_ply'] for r in rows),max_cosine_error=max(r['cosine_abs_error']for r in rows),
        correct=sum(r['rank']=='1'for r in rows),labeled=sum(r['target']!='0'for r in rows),
        ms_p50=float(np.median([r['semantic_ms']for r in rows])),ms_p95=float(np.percentile([r['semantic_ms']for r in rows],95)))
    print(report)
    (LOG/f'r4_{tag}_browser.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(report[k]==240 for k in ['same_counts','same_support','same_top1','same_source']) and report['max_cosine_error']<2e-6
def js(tag):
    names=table(LOG/'s11_audit_names.csv')
    checks=[]
    with tempfile.TemporaryDirectory(dir=D)as td,np.load(LOG/f'r4_{tag}_id_sets.npz')as z:
        p=Path(td)
        ref=[];groups=[]
        for sc in SC:
            for t in TE:
                k=sc+'-'+t
                ix=[int(r['idx'])for r in names if r['scene']==sc]
                picked=[z[f'{sc}-{i}-{t}'] for i in ix]
                np.concatenate(picked).astype('<u4').tofile(p/(k+'.ids'))
                groups.append(dict(scene=sc,t=t,offsets=np.cumsum([0]+[len(x) for x in picked]).tolist()))
                ref.append((sc,t,ix,picked))
        (p/'groups.json').write_text(json.dumps(groups))
        subprocess.run(['node',str(R/'code/r4_runtime.cjs'),str(p)],check=True)
        words=np.fromfile(out/'vocabulary.bin','<f4').reshape(159,1536)
        for sc,t,ix,picked in ref:
            k=sc+'-'+t
            logs=read(p/(k+'.json'))
            vec=np.fromfile(p/(k+'.vec'),'<f4').reshape(-1,1536)
            mu=np.fromfile(p/(k+'.mu'),'<f4').reshape(-1,32)
            data=(out/(k+'.bin')).read_bytes()
            x=web(sc,t,read(R/f'ply/{sc}/{t}.json'),data)
            for j,(idx,ids)in enumerate(zip(ix,picked)):
                m,n=pool(x,ids);y=predictor(unpack(data),m,n);scores=words@y
                h=logs[j]
                top=np.argsort(-scores)[:5] if n else np.array([],int)
                error=float(abs(scores[top]-h['cos']).max()) if n else 0
                row=dict(scene=sc,teacher=t,idx=idx,n=len(ids),seen=n,cosine_delta=error,mean_delta=float(abs(mu[j]-m).max()),
                         vector_delta=float(abs(vec[j]-y).max()),top5=int(list(top+1)==h['top']),ms=h['ms'])
                checks.append(row)
                assert n==h['seen']and row['top5'] and max(error,row['mean_delta'],row['vector_delta'])<2e-6,row
    assert len(checks)==240
    csvout(LOG/f'r4_{tag}_js.csv',checks)
    print('JS parity',len(checks),max(r['cosine_delta'] for r in checks))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--native',default='U0release');p.add_argument('--web',default='W11release')
    p.add_argument('--js',action='store_true');p.add_argument('--browser',type=Path)
    a=p.parse_args()
    compare([a.native,a.web])
    published(a.web)
    if a.js:js(a.web)
    if a.browser:browser(a.web,a.browser)

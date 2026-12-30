"""Read inference-only traces after all timed work. Do not call this module during a benchmark."""
from pathlib import Path
import csv,hashlib,io,json,math,sys
import numpy as np
here=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def obj(p):return json.loads(p.read_bytes())
def export(file,rows,write):
    h=io.StringIO();w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    raw=h.getvalue().encode('utf-8-sig')
    if write:file.write_bytes(raw)
    assert file.read_bytes()==raw,file
def pct(x):
    y=np.array(x,dtype=float)
    if not len(y):return dict.fromkeys(['p50','p95','p99','max','mean'],None)
    assert np.isfinite(y).all() and y.min()>=0
    return dict(zip(['p50','p95','p99','max','mean'],[*np.percentile(y,[50,95,99]),float(y.max()),float(y.mean())]))
def group(rows,scope):
    if scope=='all':return rows
    return [v for v in rows if scope in (v['scene'],v['teacher'],v['size'])]
STAGES='elapsed ray pick instance anchor propagation pooling mlp linear159 classification cpu'.split()
def main(write,static=False):
    suffix='_static'if static else ''
    directory='prepared' if static else 'traces'
    lock=obj(here/('protocol'+suffix+'.json'));system=obj(here/('machine'+suffix+'.json'))
    assert system['fields']==32 and system['conditions']==96
    for file,h in lock['sha'].items():assert sha(here/file)==h,file
    rays=obj(here/'rays.json')
    previous=read(here/'../studio/sem-clicks.csv')
    refs={(r['scene'],r['teacher'],int(r['view']),int(r['x']),int(r['y'])):r for r in previous}
    assert len(previous)==len(refs)==1200
    lookup=json.loads((here/'../ray/boot12.js').read_text()[12:-1])['classes']
    jobs=[];by={};models=[];parents=[];cold=[];cpu=[]
    modes=lock['modes'];teachers=lock['teachers']
    for scene,queries in rays.items():
        for t in teachers:
            loaded=[];traces={}
            for mode in modes:
                f=here/directory/f'{scene}_{t}_{mode}.json'
                u=obj(f);m=u['model'];g=u['rows']
                if static:
                    base=obj(here/'traces'/f'{scene}_{t}_{mode}.json')
                    for k in ['n','source','feature','head','geometry','vocab']:
                        assert m[k]==base['model'][k]
                    assert m['staticMs']>0 and u['index']==base['index']
                    for cohort in ('history','rows'):
                        for a,b in zip(u[cohort],base[cohort],strict=True):
                            for k in ['view','x','y','seed','seen','n','id','mean','score','top1','name','error','gap','call','waves','events','touched','ids','weight','tested']:
                                assert a[k]==b[k],(scene,t,mode,cohort,k)
                assert [m['scene'],m['teacher'],m['mode']]==[scene,t,mode]
                assert len(g)==len(queries['measure'])
                assert len(u['history'])==5
                assert [[a[k]for k in ('view','x','y')]for a in g]==queries['measure']
                assert [[a[k]for k in ('view','x','y')]for a in u['history']]==queries['warm']
                assert u['exact']==(0 if mode=='reference' else len(g))and u['novel']==(0 if mode=='reference'else 4)
                assert sum(not a['error']for a in u['history']+g)==u['forwards']
                seq=[a['call']for a in u['history']+g if a['call']is not None]
                assert seq==list(range(1,len(seq)+1))
                loaded.append(tuple(m[k]for k in ['source','feature','n','head','vocab']))
                traces[mode]=g
                parents.append(u['index'])
                models.append({**m,'setup':u['setup'],'first_ms':u['history'][0]['elapsed'],'index':u['index'],
                     'post_rss':u['rss'],'test_rays':u['exact'],'custom_rays':u['novel'],'calls':u['forwards'],'trace':sha(f)})
            assert len(set(loaded))==1
            for i,ray in enumerate(queries['measure']):
                ref=traces['reference'][i];old=refs[(scene,t,*ray)]
                for k in ('seed','n','id','seen','mean','score'):
                    if k in ('mean','score')and old['ok']=='False':continue
                    assert str(ref[k])==old[k],(scene,t,i,k)
                assert ref['name']==old['pred']or bool(ref['error'])
                for mode in modes:
                    r=traces[mode][i];match=r['seed']==ref['seed']
                    if match:
                        for k in ('n','id','seen','mean','score','top1','ids','gap','name','error'):assert r[k]==ref[k],(scene,t,mode,i,k)
                    truth=old['target']
                    rank=next((j+1 for j,k in enumerate(r['ids'])if lookup[str(k)]['zh']==truth),0)if truth else 0
                    base=dict(scene=scene,teacher=t,mode=mode,view=ray[0],x=ray[1],y=ray[2],q=old['q'],idx=old['idx'],
                        size=old['size'],object=old['name'],target=truth,top1name=r['name'],label_rank_top5=rank,
                        annotated=bool(truth),correct1=rank==1,correct3=0<rank<=3,valid=not bool(r['error']),error=r['error']or'',
                        seed=r['seed'],ref_seed=ref['seed'],id=r['id'],seen=r['seen'],n=r['n'],ref_n=ref['n'],score=r['score'],
                        same_seed=match,same_set_order=r['id']==ref['id'],same_logits=r['score']==ref['score'],
                        same_name=r['top1']==ref['top1'],late=r['elapsed']>lock['budget_ms'])
                    assert r['elapsed']>=r['total']>0
                    assert r['elapsed']+1.e-6>=sum(r[k]for k in ('ray','pick','instance','pooling','classification'))
                    base.update({k:r[k]for k in STAGES+['weight','runner','filtered','tested','hits','used','nodes','events','touched','waves']})
                    jobs.append(base)
    assert len(jobs)==3600 and sorted(parents)==list(range(96))
    for sc in rays:
        for k in ['feature','source','head']:
            assert len({m[k]for m in models if m['scene']==sc})==4
    summary=[];stages=[]
    for mode in modes:
        records=[x for x in jobs if x['mode']==mode]
        assert len(records)==1200
        for scope in ['all','large','small','dtu',*teachers,*rays]:
            d=group(records,scope);n=len(d)
            full=[r for r in d if r['valid']]
            counts=['valid','late','same_seed','same_set_order','same_logits','same_name','annotated','correct1','correct3']
            z=dict(mode=mode,scope=scope,n=n,**{k:sum(r[k]for r in d)for k in counts},late_full=sum(r['late']for r in full),
                mean_ids=np.mean([r['n']for r in d]),mean_waves=np.mean([r['waves']for r in d]),
                cpu_pct=100*sum(r['cpu']for r in d)/sum(r['elapsed']for r in d))
            z.update(pct([r['elapsed']for r in d]))
            z.update({'full_'+k:v for k,v in pct([r['elapsed']for r in full]).items()})
            for stage in STAGES:
                vals=[r[stage]for r in full];summary_stage=pct(vals)
                stages.append(dict(mode=mode,scope=scope,stage=stage,n=len(vals),over100=sum(v>100 for v in vals),**summary_stage))
            summary.append(z)
    failures=[r for r in jobs if r['late']or not r['valid']or not r['same_seed']]
    for fn,data in [('results.csv',jobs),('summary.csv',summary),('breakdown.csv',stages),('models.csv',models)]:
        export(here/fn.replace(".csv",suffix+".csv"),data,write)
    if failures:export(here/('differences'+suffix+'.csv'),failures,write)
    for m in summary:
        if m['scope']in ('all','large','small','dtu'):print(m['mode'],m['scope'],*[m[k]for k in ('n','valid','late','same_seed','same_name','annotated','correct1','correct3')],*[round(m[k],4)for k in ('p50','p95','max')])
    print('Historical reference confirmed',len(refs),'independent geometric BVH comparisons',sum(x['test_rays']for x in models),'new poses and off-grid',sum(x['custom_rays']for x in models))
    return jobs,models,summary,stages
if __name__=='__main__':main('--write'in sys.argv,'--static'in sys.argv)

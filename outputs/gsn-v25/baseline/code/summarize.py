"""Summarise fixed seed interventions. No two-dimensional targets or scores."""
from replay import D,T,S,table,store,sha,read,layout
import gzip,json,sys
import numpy as np
def records(arm,native=False):
    pairs,metrics=layout(native)
    out=[]
    for s in S:
      for t in T:
        tag=s+'_'+t
        with gzip.open(metrics/arm/(tag+'.json.gz'),'rt') as h:r=json.load(h)
        assert r['tag']==tag and r['arm']==arm
        assert r['locked_sha']==read(pairs/'manifest.json')[tag]==sha((pairs/(tag+'.json')).read_bytes())
        assert len(r['matched'])==sum(a['n'] for a in r['structural'])==sum(a['total'] for a in r['trials'])
        r.update(scene=s,teacher=t)
        out.append(r)
    return out

def counts(sub):
    n=len(sub);pair=[x for x in sub if x['seed']>=0];tried=len(pair)
    hit=[x for x in pair if x['first']>0]
    hard=sum(x['state']<0 for x in hit)
    fire=sum(x['fired']>0 for x in hit)
    wait=sum(x['state']==0 and not x['fired'] for x in hit)
    assert len(hit)==hard+fire+wait
    return dict(n=n,paired=tried,unpaired=n-tried,unpaired_now_live=sum(x['seed']<0 and x['has_inbound']>0 for x in sub),
        anchor=sum(x['anchor'] for x in pair),hit=len(hit),hit_tick1=sum(x['first']==1 for x in hit),
        first_same_sender=sum(x['first_sender']==x['seed'] for x in hit),
        hard=hard,first_wait=sum(x['state']==0 for x in hit),wait_end=wait,fired=fire,fired_tick1=sum(x['fired']==1 for x in hit),
        first_fire=sum(x['state']>0 for x in hit),same=sum(x['mechanism']==1 for x in hit),cross=sum(x['mechanism']==2 for x in hit),
        delayed=sum(x['fired']>x['first'] for x in hit),terminal=sum(x['terminal'] for x in hit),
        final=fire+sum(x['terminal'] for x in hit),fixed_seed_fired_pct=100*fire/tried if tried else None)
def selfstats(trials):
    rows=[r for t in trials for r in t['rows']]
    extra=np.asarray([r['fired'] for r in rows])
    return dict(seeds=len(rows),sent=sum(r['touched']>0 for r in rows),hit=sum(r['touched'] for r in rows),
        hard=sum(r['hard'] for r in rows),relay_seeds=int((extra>0).sum()),relay_total=int(extra.sum()),
        extra_p50=float(np.median(extra)) if rows else None,extra_p95=float(np.quantile(extra,.95)) if rows else None,
        extra_max=int(extra.max()) if rows else None,extra_terminal=sum(r['added_terminal'] for r in rows),
        selected_nontrivial=sum(r['selected']>1 for r in rows))
def clicks(archive,group):
    rows=[q for a in archive for q in a['rows']]
    records=[r for a in archive for r in a['groupSummary'] if group=='all' or r['group']==group]
    key='legacy_' if group=='all' else ''
    hit=key+'touched' if key else 'focus'
    return dict(queries=len(rows),stimuli_inside=sum(q.get('seed_group',0)>=(1 if key else 2) for q in rows),
        touched_queries=sum(q[hit]>0 for q in rows),touched=sum(q[hit] for q in rows),
        **{k:sum(q[key+k] for q in rows) for k in ['stop','fired','wait','terminal']},
        **{k:sum(q[k] for q in records) for k in ['distinct_touched','distinct_fired','distinct_terminal']})
def anchorstats(records,group):
    anchors=[x for r in records for x in r.get('anchored',[]) if group=='all' or x['group']==2]
    n=len(anchors)
    tried=[x for x in anchors if x['first']>0]
    missed=n-len(tried)
    hard=sum(x['state']==-1 for x in tried)
    waiting=sum(x['state']==0 and not x['fired'] for x in tried)
    fired=sum(x['fired']>0 for x in tried)
    assert n==missed+hard+waiting+fired
    return dict(n=n,old_unpaired=sum(x['oldNoLink'] for x in anchors),
                old_unpaired_fired=sum(x['oldNoLink'] and x['fired']>0 for x in anchors),
                single_hop=sum(x['hops']==1 for x in anchors),max_hops=max((x['hops'] for x in anchors),default=0),
                hit=len(tried),missed=missed,tick1=sum(x['first']==1 for x in tried),first_ring=sum(x['first_arc']==2 for x in tried),
                direct_hit=sum(x['seed']==x['first_sender'] for x in tried),hard=hard,wait_end=waiting,fired=fired,
                same=sum(x['mechanism']==1 for x in tried),cross=sum(x['mechanism']==2 for x in tried),
                terminal=sum(x['terminal'] for x in tried),max_tick=max((x['fired'] for x in tried),default=0))
def aggregate(arm,native=False):
    pairs,metrics=layout(native);folder=metrics/arm;load=records(arm,native)
    out={x:[] for x in ['matched','breakdown','forced','paths','history','anchored','retention']}
    main={}
    def collect(sub,scene,teacher,group):
        rows=[x for r in sub for x in r['matched'] if group=='all' or x['group']==2]
        gate=[x for r in sub for x in r['trials'] if group=='all' or x['group']==group]
        graph=[x for r in sub for x in r['structural'] if group=='all' or x['group']==group]
        archive=[x for r in sub for x in r['results'] if x['set']=='archive']
        index=dict(arm=arm,scene=scene,teacher=teacher,group=group)
        entry=dict(matched=counts(rows),forced=selfstats(gate),history=clicks(archive,group),anchored=anchorstats(sub,group),
                   paths={k:sum(x[k] for x in graph) for k in graph[0] if k!='group'})
        assert entry['matched']['n']==entry['forced']['seeds']==entry['paths']['n']
        for k,v in entry.items():out[k].append({**index,**v})
        for origin in ['anchor','unassigned']:
            for orientation in ['forward','reverse','all']:
                block=[x for x in rows if x['seed']>=0 and x['anchor']==(origin=='anchor') and
                       (orientation=='all' or x['dir']==(orientation=='reverse'))]
                out['breakdown'].append({**index,'original_sender':origin,'orientation':orientation,**counts(block)})
        for link in ('same','reversed','removed','silent','local','lost'):
            labels={'local':('same','reversed'),'lost':('removed','silent')}.get(link,(link,))
            block=[x for x in rows if x['seed']>=0 and x.get('link','same') in labels]
            out['retention'].append({**index,'link':link,**counts(block),
                'with_ring':sum(x.get('ring',0) for x in block)})
        if scene==teacher=='all':main[group]=entry
    for group in ('stranded','all'):
        collect(load,'all','all',group)
        for s in S:
            collect([r for r in load if r['scene']==s],s,'all',group)
        for t in T:
            collect([r for r in load if r['teacher']==t],'all',t,group)
        for r in load:collect([r],r['scene'],r['teacher'],group)
    for key,rows in out.items():table(folder/(key+'.csv'),rows)
    for group,n in ([('stranded',30285),('all',32371)] if native else [('stranded',30160),('all',32304)]):
        assert main[group]['matched']['n']==n
    main.update(old_ceiling=[min(r['ceiling'] for r in load),max(r['ceiling'] for r in load)],
                old_min_support=[min(r['min_support'] for r in load),max(r['min_support'] for r in load)])
    store(folder/'counterfactual.json',main)
    print(arm,main['stranded'],flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--native-cohort',action='store_true')
    parser.add_argument('arms',nargs='+');args=parser.parse_args()
    for arm in args.arms:aggregate(arm,args.native_cohort)

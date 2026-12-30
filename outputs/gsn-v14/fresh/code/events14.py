"""Audit conservation of terminal-only, forwarding and dormant receiver counts."""
from fresh14_ablate import variants
from fresh14_report import *
from edge14_report import edge_groups
import sys
def describe(arms):
    old=historical_seeds();ranks=distance_ranks()
    totals=[];detail=[]
    fields=('same','cross','terminal','stop','wait','touched','invalid')
    for rev in arms:
        data,w=read_scores(rev)
        groups=defaultdict(list)
        clicks={(r['scene'],r['teacher'],r['src'],r['x'],r['y']):r for r in data if r['source']=='1'}
        for g in w['replays']:
            for q in g['items']+[g['control']]:
                e=q.get('events')or{}
                c={k:(0 if e.get(k) is None else e[k]) for k in fields}
                assert all(isinstance(z,int)and z>=0 for z in c.values())
                if q['seed']<0:assert q['n']==0 and not any(c.values())
                else:
                    assert e
                    assert q['n']==1+c['same']+c['cross']+c['terminal']
                    assert c['same']+c['cross']+c['terminal']+c['stop']+c['wait']==c['touched']
                if q is g['control']:continue
                a=clicks[g['scene'],g['teacher'],str(q['view']),str(q['x']),str(q['y'])]
                a['archive_seed']=int((a['scene'],int(a['picked']))in old)
                a['rank']=ranks[a['scene'],a['idx'],a['draw']][1]
                z={'arm':'V'+rev,**{k:a[k]for k in ('teacher','scene','idx','src','draw','x','y','picked','n')},**c}
                detail.append(z)
                for t in ('all',g['teacher']):
                    for group in edge_groups(a):groups[group,t].append(z)
        for (group,t),records in groups.items():
            c={k:sum(r[k]for r in records)for k in fields}
            touched=max(1,c['touched']);running=c['same']+c['cross'];selected=running+c['terminal']
            totals.append(dict(arm='V'+rev,teacher=t,group=group,n=len(records),**c,
                               mean_selected=sum(int(r['n'])for r in records)/len(records),
                               terminal_per_prompt=c['terminal']/len(records),
                               terminal_fraction=c['terminal']/max(1,selected),stop_fraction=c['stop']/touched,
                               wait_fraction=c['wait']/touched,cross_forward=c['cross']/max(1,running)))
    assert len(detail)==240*N*len(arms)
    return {'events14.csv':totals,'events14_queries.csv':detail}
if __name__=='__main__':
    dry='--dry'in sys.argv
    for name,records in describe(('12','13')if dry else variants()).items():
        if '--check'in sys.argv:assert table(records)==(OUT/name).read_bytes()
        elif not dry:(OUT/name).write_bytes(table(records))
        print('Terminal event conservation checked',name,len(records))

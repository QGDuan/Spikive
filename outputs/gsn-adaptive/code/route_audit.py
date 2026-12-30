"""Separate the effect of routing from the selected timing policy on a fixed reconstruction."""
from analysis_extended import *
def run(partial):
    records=[]; summary=[]; pack={};examples={}
    for a in ARMS:
        cases=defaultdict(dict);events={}
        for s in SCENES:
            if partial and not (M/f'bench_{a}_{s}.csv').exists():continue
            for z in read(f'trace_{a}_{s}.csv'):
                if z['method']=='same':events[pk({**z,'view':z['src']})]=int(z['second'])
            for z in read(f'results_{a}_{s}.csv'):
                if z['method']in ('rbf','same','adaptive','guarded','scale')and z['source']=='True'and int(z['seed'])>=0:cases[pk(z)][z['method']]=z
        if not cases:continue
        subsets=defaultdict(list)
        for q,rows in cases.items():
            r=rows['same'];second=events[q]
            if not second:assert all(r[k]==rows['rbf'][k] for k in ['iou','hash','n'])
            rec=dict(arm=a,**{k:r[k]for k in ['scene','idx','name','size','direction','src','click','x','y','seed']},second=second,
                     **{m:float(z['iou'])for m,z in rows.items()},local_n=int(rows['rbf']['n']),routed_n=int(r['n']),selected=int(rows['scale']['n']))
            rec.update(route=rec['same']-rec['rbf'],time=rec['adaptive']-rec['same'],guard=rec['guarded']-rec['same'],protected=rec['scale']-rec['same'])
            records.append(rec)
            for g in ['all','secondary'if second else 'local',rec['size']]:
                subsets[g].append(rec)
            if r['click']=='0'and r['direction']=='A':
                subsets['examples'].append(rec)
                if r['size']!='dtu':subsets['center'].append(rec)
        for g,v in subsets.items():
            row={'arm':a,'group':g,'n':len(v),'second':sum(r['second']for r in v)}
            for k in ['rbf','same','adaptive','guarded','scale']:row[k]=mean(r[k]for r in v)
            for k in ['route','time','guard','protected']:
                row[k]=mean(r[k]for r in v)
                row[k+'_loss10']=sum(r[k]<-.10 for r in v)
                row[k+'_gain10']=sum(r[k]>.10 for r in v)
            summary.append(row);pack[a+'.'+g]=row
        examples[a]=subsets['examples']
    write('routing_by_click',records);write('routing_summary',summary)
    (ROOT/'routes.js').write_text('window.ROUTES='+json.dumps(dict(data=pack,examples=examples),ensure_ascii=False,separators=(',',':'))+';\n')
    for x in summary:
        if x['group']=='all':print(x)
if __name__=='__main__':run('--partial'in sys.argv)

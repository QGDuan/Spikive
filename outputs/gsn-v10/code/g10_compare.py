"""Paired 3D projection audit, with each physical scene as a resampling unit."""
from g10_eval import *
import itertools
HEAD=('all','small','large','garden','garden_large','horse','horse_large','room','lounge','truck','bonsai','plate','handle',
      'scan24','scan97','scan97_clean','five','B','reverse','all_queries','all_projections')
PRIMARY=('V8','V9','I','K','S','G','Q','L','U','WI','WS','WG','WJ','WK','WQ','WU','E','J','N','CA','Z','WZ')
AUXILIARY=('C','R','V','H','D','Y','M','F','X','O','PI','PK','PF','PG','XP','PO','PQ','PL','PE','T','A','B','AB')
PAIRS=(('V8','V9'),('V8','I'),('V9','I'),('V9','G'),('V9','Q'),('V9','U'),('V9','WU'),('V8','WU'),
       ('I','K'),('I','S'),('I','G'),('I','Q'),('I','WI'),('S','WS'),('S','G'),('G','WG'),('G','Q'),
       ('Q','L'),('Q','WQ'),('Q','U'),('U','WU'),('WQ','WU'),('WG','WK'),('WJ','WK'),
       ('G','X'),('G','O'),('F','G'),('PI','I'),('PG','G'),('PQ','Q'),('K','Q'),('V9','L'),
       ('Q','T'),('Q','A'),('Q','B'),('Q','AB'),('Q','CA'),('Q','E'),('Q','J'),('Q','N'),
       ('V9','Z'),('V8','Z'),('V8','WZ'),('V9','WZ'),('U','Z'),('Z','WZ'),('WU','WZ'),
       ('WQ','WZ'),('Q','Z'),('I','Z'),('I','WZ'),('E','N'))
CROSS={'U','WU','WJ','WK','Z','WZ'}
FIELDS=('iou','precision','recall','fp','fn','bleed','n','ms','cpu_ms','layers','picked')

def metrics(tags):
    ref={}
    for sc in SC:ref.update(audit.reference(sc))
    keys=list(ref);groups=stat8.indexed(ref)
    arr={};views={};summary=[];archive=[]
    for tag in tags:
        prior=tag in ('V8','V9')
        code=('I'if tag=='V9'else 'B')if prior else tag
        source=H.parent/f'gsn-v9/metrics/general9_{code}' if prior else MET/f'g10_{tag}'
        rs=ev.read_csv(Path(str(source)+'_views.csv'))
        ix={(r['teacher'],audit.key(r)):r for r in rs}
        assert len(ix)==len(rs)==3044
        views[tag]=ix
        arr[tag]={field:np.asarray([[float(ix[t,key][field]or 0)for key in keys]for t in T])for field in FIELDS}
        for sc,t in (()if prior else itertools.product(SC,T)):
            src=tag
            ids,timing=read_ids(sc,t,src)
            qs=ev.tasks(sc)
            assert len(ids)==len(qs)
            with np.load(ROOT/f'masks/{sc}_{t}_{tag}.npz')as masks:
                lines={}
                for r in rs:
                    if r['teacher']!=t or r['scene']!=sc:continue
                    lines.setdefault(audit.key(r)[:-1],[]).append(r)
                checked=seen=0
                for k,(seq,q)in enumerate(zip(ids,qs)):
                    values=lines[sc,q['direction'],q['idx'],q['click'],q['src']]
                    seed=int(timing['seeds'][k])
                    assert (seed==-1 and not len(seq))or(seed==int(seq[0])and len(np.unique(seq))==len(seq))
                    assert sum(r['source']=='True'for r in values)==1
                    for r in values:
                        assert int(r['picked'])==seed and int(r['n'])==len(seq) and sha(seq)==r['sha256']
                        if q['direction']=='A'and q['click']==0:
                            bits=masks[f"i{q['idx']}_v{r['view']}"]
                            assert int(np.unpackbits(bits).sum())==int(r['px'])
                            checked+=1
                        seen+=1
                assert checked==len(masks.files)
            archive.append(dict(method=tag,scene=sc,teacher=t,queries=len(qs),views=seen,masks=checked,
                                geometry=values[0]['geometry'],ids_file=src,
                                ids_sha256=sha((ROOT/f'ids/{sc}_{t}_{src}.npz').read_bytes()),
                                masks_sha256=sha((ROOT/f'masks/{sc}_{t}_{tag}.npz').read_bytes())))
        compact=ev.read_csv(source.with_suffix('.csv'))
        for row in compact:
            if row['group'] in HEAD:
                j=groups[row['group']]
                i=slice(None)if row['teacher']=='mean' else T.index(row['teacher'])
                assert abs(arr[tag]['iou'][i][...,j].mean()-float(row['iou']))<1.e-9
                summary.append(dict(row,method=tag))
    audit.save_csv(MET/'g10_archive.csv',archive)
    audit.save_csv(MET/'g10_summary.csv',summary)
    targets=[];comparison=[];intervals=[];physical=[]
    for old,new in PAIRS:
        if old not in tags or new not in tags:continue
        o,n=arr[old],arr[new]
        if (old not in CROSS and new not in CROSS) or {old,new}.issubset({'U','WU','Z','WZ'}) or {old,new}=={'WJ','WK'}:
            assert np.array_equal(o['picked'],n['picked'])
        for t in (*T,'mean'):
            s=slice(None)if t=='mean'else slice(T.index(t),T.index(t)+1)
            for grp in HEAD:
                j=groups[grp]
                label=dict(reference=old,method=new,teacher=t,group=grp)
                def vec(a,k):return a[k][s][:,j]
                d=(vec(n,'iou')-vec(o,'iou')).mean(0)
                result=dict(**label,n=len(j),seed_changes=int((vec(n,'picked')!=vec(o,'picked')).sum()),baseline=vec(o,'iou').mean(),iou=vec(n,'iou').mean(),delta=d.mean(),
                           **stat8.paired_directions(d),worst=d.min(),best=d.max(),mae=np.abs(vec(n,'iou')-vec(o,'iou')).mean(),
                           precision_delta=(vec(n,'precision')-vec(o,'precision')).mean(),recall_delta=(vec(n,'recall')-vec(o,'recall')).mean(),
                           fp_delta=int((vec(n,'fp')-vec(o,'fp')).sum()),fn_delta=int((vec(n,'fn')-vec(o,'fn')).sum()),
                           bleed_delta=int((vec(n,'bleed')-vec(o,'bleed')).sum())if grp.startswith('scan')else '')
                comparison.append(result)
                if t=='mean'and grp in stat8.PROBES:
                    block,ci=stat8.clustered(d,j,keys,label)
                    physical.extend(block)
                    if ci:intervals.append(ci)
            for j in list(groups['all'])+list(groups['scan24'])+list(groups['scan97']):
                key=keys[j];meta=views[new][T[0],key]
                row=dict(reference=old,method=new,teacher=t,**{k:meta[k]for k in ('scene','direction','idx','click','src','x','y','view','name','size')})
                for field in ('iou','precision','recall','n','fp','fn','bleed'):
                    row['base_'+field]=o[field][s,j].mean();row[field]=n[field][s,j].mean()
                targets.append(dict(**row,delta=row['iou']-row['base_iou']))
    audit.save_csv(MET/'g10_targets.csv',targets)
    audit.save_csv(MET/'g10_compare.csv',comparison)
    audit.save_csv(MET/'g10_intervals.csv',intervals)
    audit.save_csv(MET/'g10_physical.csv',physical)
    print(len(tags),'methods',sum(a['views']for a in archive),'projections',sum(a['masks']for a in archive),'checked masks')
    for tag in tags:
        print(tag,' '.join(f"{k}={100*arr[tag]['iou'][:,groups[k]].mean():.2f}"for k in ('all','small','large','horse','garden','garden_large','B','scan97')))
if __name__=='__main__':
    tags=sys.argv[1:]or [t for t in PRIMARY+AUXILIARY if t in ('V8','V9') or (MET/f'g10_{t}_views.csv').exists()]
    metrics(tags)
